#include "HSTUAttention.h"

#include <algorithm>
#include <set>

#include "../Model.h"
#include "../Tensor.h"

HSTUAttention::HSTUAttention(SimulationConfig config, Model* model, onnx::NodeProto& node_proto,
                             uint32_t target_core)
    : Operation(config, model, node_proto, target_core) {
  _block_keys = _config.core_config[target_core].core_width;
  _rows_per_gemm = _config.core_config[target_core].core_height;
  _q_chunk = 0;
  _lookahead = true;
  for (auto attribute : node_proto.attribute()) {
    if (attribute.name() == "block_keys") {
      _block_keys = attribute.i();
    } else if (attribute.name() == "q_chunk") {
      _q_chunk = attribute.i();
    } else if (attribute.name() == "rows_per_gemm") {
      _rows_per_gemm = attribute.i();
    } else if (attribute.name() == "lookahead") {
      _lookahead = attribute.i() != 0;
    } else if (attribute.name() == "q_lens") {
      _q_lens.assign(attribute.ints().begin(), attribute.ints().end());
    } else if (attribute.name() == "kv_lens") {
      _kv_lens.assign(attribute.ints().begin(), attribute.ints().end());
    }
  }

  if (_inputs.size() != 3) {
    spdlog::error("[HSTUAttention] {}: expected inputs (q, k, v), got {}", _name, _inputs.size());
    exit(EXIT_FAILURE);
  }
  _q_shape = get_input(0)->get_dims();
  _kv_shape = get_input(1)->get_dims();
  std::vector<uint32_t> v_shape = get_input(2)->get_dims();
  if (_q_shape.size() != 3 || _kv_shape.size() != 3 || v_shape != _kv_shape ||
      _q_shape[0] != _kv_shape[0] || _q_shape[2] != _kv_shape[2]) {
    spdlog::error("[HSTUAttention] {}: need q [H, C, D], k and v [H, N, D]; got q {}, k {}, v {}", _name,
                  _q_shape, _kv_shape, v_shape);
    exit(EXIT_FAILURE);
  }
  _heads = _q_shape[0];
  _q_len = _q_shape[1];
  _dk = _q_shape[2];
  _kv_len = _kv_shape[1];
  if (_q_chunk == 0 || _q_chunk > _q_len) _q_chunk = _q_len;
  if (_q_lens.empty()) _q_lens.assign(_heads, _q_len);
  if (_kv_lens.empty()) _kv_lens.assign(_heads, _kv_len);
  auto fits = [&](const std::vector<uint32_t>& lens, uint32_t most) {
    return lens.size() == _heads &&
           std::all_of(lens.begin(), lens.end(), [&](uint32_t n) { return n > 0 && n <= most; });
  };
  if (!fits(_q_lens, _q_len) || !fits(_kv_lens, _kv_len)) {
    spdlog::error("[HSTUAttention] {}: q_lens and kv_lens need {} values in 1..{} and 1..{}", _name, _heads,
                  _q_len, _kv_len);
    exit(EXIT_FAILURE);
  }
  if (_block_keys == 0 || _rows_per_gemm == 0) {
    spdlog::error("[HSTUAttention] {}: block_keys and rows_per_gemm must be positive", _name);
    exit(EXIT_FAILURE);
  }

  _out_shape = _q_shape;
  Tensor* predefined = _model->find_tensor(node_proto.output(0));
  if (predefined == nullptr) {
    std::unique_ptr<Tensor> output_tensor =
        std::make_unique<Tensor>(_id, node_proto.output(0), _out_shape, _config.precision, false);
    _outputs.push_back(output_tensor.get()->get_id());
    _model->add_tensor(std::move(output_tensor));
  } else {
    predefined->redefine_tensor(_id, _out_shape);
    _outputs.push_back(predefined->get_id());
  }
}

uint32_t HSTUAttention::keys_in_block(uint32_t block) {
  return std::min(_block_keys, _kv_len - block * _block_keys);
}

void HSTUAttention::initialize_tiles(MappingTable& mapping_table) {
  const uint32_t prec = _config.precision;
  const uint32_t acc_prec = _config.full_precision;
  const uint32_t req = _config.dram_req_size;
  const uint64_t row_req = ceil_div(_dk * prec, req);               // DRAM requests per q/K/V/O row
  const uint64_t spad_half = (uint64_t)_config.core_config[target_core].spad_size * 1024 / 2;
  const uint64_t acc_half = (uint64_t)_config.core_config[target_core].accum_spad_size * 1024 / 2;

  /* Capacity check up front: ONNXim would otherwise stop with a bare "MVIN issue panic". */
  const uint64_t spad_need = ((uint64_t)_q_chunk + 2ull * _kv_len) * row_req * req;
  const uint64_t acc_need = ((uint64_t)ceil_div(_q_chunk * _dk * acc_prec, req) +
                             2ull * ceil_div(_q_chunk * _block_keys * acc_prec, req)) * req;
  spdlog::info("[HSTUAttention] {}: H {} C {} N {} D {}, block_keys {}, q_chunk {}, rows_per_gemm {}, lookahead {}",
               _name, _heads, _q_len, _kv_len, _dk, _block_keys, _q_chunk, _rows_per_gemm, _lookahead);
  spdlog::info("[HSTUAttention] SPAD per tile {} B of {} B (half of spad_size); ACCUM per tile {} B of {} B",
               spad_need, spad_half, acc_need, acc_half);
  if (spad_need > spad_half || acc_need > acc_half) {
    spdlog::error("[HSTUAttention] scratchpad too small: set spad_size >= {} KB and accum_spad_size >= {} KB",
                  2 * spad_need / 1024 + 1, 2 * acc_need / 1024 + 1);
    exit(EXIT_FAILURE);
  }

  uint32_t fused_op_id = 0;
  double flop = 0;
  uint64_t read_req = 0, write_req = 0;
  for (uint32_t head = 0; head < _heads; head++) {
    const uint32_t q_len = _q_lens[head];
    const uint32_t q_chunks = ceil_div(q_len, _q_chunk);
    _kv_len = _kv_lens[head];
    flop += 4.0 * q_len * _kv_len * _dk;
    read_req += ((uint64_t)q_len + (uint64_t)q_chunks * 2 * _kv_len) * row_req;
    write_req += (uint64_t)q_len * row_req;
    for (uint32_t qc = 0; qc < q_chunks; qc++) {
      uint32_t q_offset = qc * _q_chunk;
      uint32_t q_rows = std::min(_q_chunk, q_len - q_offset);
      std::unique_ptr<Tile> tile = std::make_unique<Tile>(Tile{
          .status = Tile::Status::INITIALIZED,
          .optype = "HSTUAttention",
          .layer_id = _id,
          .fused_op_id = fused_op_id++,
          .batch = head,
          .Q = 1,
          .P = 1,
          .M = qc,
          .C = 1,
          .S = 1,
          .R = 1,
          .accum = false,
          .core_id = -1,
      });
      _tiles.push_back(std::move(tile));
      emit_tile_instructions(_tiles.back().get(), head, q_offset, q_rows);
    }
  }

  /* What the run should show, for checking against Ramulator2's request counters and the analytical model */
  spdlog::info("[HSTUAttention] tiles {}, GFLOP {:.3f}", _tiles.size(), flop / 1e9);
  spdlog::info("[HSTUAttention] expected DRAM read requests {} write requests {} ({} B each)", read_req, write_req,
               req);
}

void HSTUAttention::emit_tile_instructions(Tile* tile, uint32_t head, uint32_t q_offset, uint32_t q_rows) {
  const uint32_t prec = _config.precision;
  const uint32_t acc_prec = _config.full_precision;
  const uint32_t req = _config.dram_req_size;
  const uint32_t epa = std::max(1u, req / prec);  // elements per DRAM request

  /* On-chip layout of this tile. Every K/V block has its own SPAD address (ONNXim cannot reload one inside a
   * tile); O and the two score buffers live in ACCUM and are accumulated into / reused. */
  _row_bytes = ceil_div(_dk * prec, req) * req;
  _num_blocks = ceil_div(_kv_len, _block_keys);
  _sp_q = SPAD_BASE;
  _sp_k_base = _sp_q + (addr_type)q_rows * _row_bytes;
  _sp_v_base = _sp_k_base + (addr_type)_kv_len * _row_bytes;
  _o_units = ceil_div(q_rows * _dk * acc_prec, req);
  _l_units = ceil_div(q_rows * _block_keys * acc_prec, req);
  _acc_o = ACCUM_SPAD_BASE;
  _acc_l[0] = _acc_o + (addr_type)_o_units * req;
  _acc_l[1] = _acc_l[0] + (addr_type)_l_units * req;

  /* q once per tile */
  emit_movin(tile, _INPUT_OPERAND, _q_shape, head, q_offset, q_rows, _sp_q);

  auto load_block = [&](uint32_t block) {
    uint32_t row_begin = block * _block_keys;
    uint32_t rows = keys_in_block(block);
    emit_movin(tile, _INPUT_OPERAND + 1, _kv_shape, head, row_begin, rows,
               _sp_k_base + (addr_type)row_begin * _row_bytes);
    emit_movin(tile, _INPUT_OPERAND + 2, _kv_shape, head, row_begin, rows,
               _sp_v_base + (addr_type)row_begin * _row_bytes);
  };

  /* Key-block sweep. Block j+1 is loaded before block j is computed (double buffering through issue order). */
  load_block(0);
  for (uint32_t j = 0; j < _num_blocks; j++) {
    if (j + 1 < _num_blocks) load_block(j + 1);
    emit_qk(tile, j, q_rows);
    if (_lookahead) {
      /* PV of the previous block runs on the array while SWISH of this block runs on the vector unit */
      if (j > 0) emit_pv(tile, j - 1, q_rows);
      emit_swish(tile, j, q_rows);
    } else {
      emit_swish(tile, j, q_rows);
      emit_pv(tile, j, q_rows);
    }
  }
  if (_lookahead) emit_pv(tile, _num_blocks - 1, q_rows);

  /* O *= 1/n, then write O back */
  tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
      .opcode = Opcode::MUL,
      .dest_addr = _acc_o,
      .size = _o_units,
      .compute_size = q_rows * _dk * acc_prec,
      .src_addrs = std::vector<addr_type>{_acc_o},
      .tile_m = q_rows,
      .src_from_accum = true,
  }));
  addr_type out_addr = get_operand_addr(_OUTPUT_OPERAND);
  std::set<addr_type> out_addrs;
  for (uint32_t r = 0; r < q_rows; r++) {
    for (uint32_t d = 0; d < _dk; d += epa) {
      out_addrs.insert(out_addr + make_address({head, q_offset + r, d}, _out_shape));
    }
  }
  tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
      .opcode = Opcode::MOVOUT,
      .dest_addr = _acc_o,
      .size = (uint32_t)out_addrs.size(),
      .src_addrs = std::vector<addr_type>(out_addrs.begin(), out_addrs.end()),
      .operand_id = _OUTPUT_OPERAND,
  }));
}

void HSTUAttention::emit_movin(Tile* tile, uint32_t operand, std::vector<uint32_t>& shape, uint32_t head,
                               uint32_t row_begin, uint32_t rows, addr_type spad_addr) {
  const uint32_t epa = std::max(1u, _config.dram_req_size / _config.precision);
  addr_type base = get_operand_addr(operand);
  std::set<addr_type> addrs;
  for (uint32_t r = row_begin; r < row_begin + rows; r++) {
    for (uint32_t d = 0; d < _dk; d += epa) {
      addrs.insert(base + make_address({head, r, d}, shape));
    }
  }
  tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
      .opcode = Opcode::MOVIN,
      .dest_addr = spad_addr,
      .size = (uint32_t)addrs.size(),
      .src_addrs = std::vector<addr_type>(addrs.begin(), addrs.end()),
      .operand_id = operand,
  }));
}

/* S_j = q . K_j^T: the K_j sub-tile [k x m] is the stationary weight, the q rows stream through. */
void HSTUAttention::emit_qk(Tile* tile, uint32_t block, uint32_t q_rows) {
  const uint32_t height = _config.core_config[target_core].core_height;
  const uint32_t width = _config.core_config[target_core].core_width;
  const uint32_t keys = keys_in_block(block);
  const addr_type sp_k = _sp_k_base + (addr_type)block * _block_keys * _row_bytes;
  for (uint32_t m0 = 0; m0 < keys; m0 += width) {       // score columns (keys)
    uint32_t m = std::min(width, keys - m0);
    for (uint32_t k0 = 0; k0 < _dk; k0 += height) {     // reduction over d
      uint32_t k = std::min(height, _dk - k0);
      bool first = true;
      for (uint32_t n0 = 0; n0 < q_rows; n0 += _rows_per_gemm) {
        uint32_t n = std::min(_rows_per_gemm, q_rows - n0);
        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = first ? Opcode::GEMM_PRELOAD : Opcode::GEMM,
            .dest_addr = _acc_l[block % 2],
            .size = _l_units,
            .compute_size = n,
            .src_addrs = std::vector<addr_type>{_sp_q, sp_k},
            .tile_m = m,
            .tile_k = k,
            .tile_n = n,
        }));
        first = false;
      }
    }
  }
}

/* P_j = silu(S_j), in place in ACCUM. compute_size is in bytes of fp32 scores, so the vector unit's lane count
 * is vector_process_bit / 32. */
void HSTUAttention::emit_swish(Tile* tile, uint32_t block, uint32_t q_rows) {
  const uint32_t keys = keys_in_block(block);
  tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
      .opcode = Opcode::SWISH,
      .dest_addr = _acc_l[block % 2],
      .size = _l_units,
      .compute_size = q_rows * keys * _config.full_precision,
      .src_addrs = std::vector<addr_type>{_acc_l[block % 2]},
      .tile_m = q_rows,
      .src_from_accum = true,
  }));
}

/* O += P_j . V_j: the V_j sub-tile [k x m] is the stationary weight, the P rows stream from ACCUM. */
void HSTUAttention::emit_pv(Tile* tile, uint32_t block, uint32_t q_rows) {
  const uint32_t height = _config.core_config[target_core].core_height;
  const uint32_t width = _config.core_config[target_core].core_width;
  const uint32_t keys = keys_in_block(block);
  const addr_type sp_v = _sp_v_base + (addr_type)block * _block_keys * _row_bytes;
  for (uint32_t m0 = 0; m0 < _dk; m0 += width) {        // output columns (d)
    uint32_t m = std::min(width, _dk - m0);
    for (uint32_t k0 = 0; k0 < keys; k0 += height) {    // reduction over keys
      uint32_t k = std::min(height, keys - k0);
      bool first = true;
      for (uint32_t n0 = 0; n0 < q_rows; n0 += _rows_per_gemm) {
        uint32_t n = std::min(_rows_per_gemm, q_rows - n0);
        tile->instructions.push_back(std::make_unique<Instruction>(Instruction{
            .opcode = first ? Opcode::GEMM_PRELOAD : Opcode::GEMM,
            .dest_addr = _acc_o,
            .size = _o_units,
            .compute_size = n,
            .src_addrs = std::vector<addr_type>{_acc_l[block % 2], sp_v},
            .tile_m = m,
            .tile_k = k,
            .tile_n = n,
            .src_from_accum = true,
        }));
        first = false;
      }
    }
  }
}
