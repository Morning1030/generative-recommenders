#pragma once
/*
 * Fused HSTU candidate attention for ONNXim (commit 8599bee), default (ONNX) mode.
 *
 * Per head the op computes, key block by key block,
 *     S_j = q . K_j^T            [Cq x Bk]   (systolic array, fp32 in ACCUM)
 *     P_j = silu(S_j)                         (vector unit, SWISH opcode; alpha is folded into q)
 *     O  += P_j . V_j            [Cq x D]    (systolic array, fp32 in ACCUM)
 * and finally O *= 1/n (one MUL) and writes O back. HSTU has no softmax, so there is no running max, sum or
 * rescale. S and P never leave the core.
 *
 * ONNX node:  HSTUAttention(q [H, C, D], k [H, N, D], v [H, N, D]) -> o [H, C, D]
 *   H = users x heads of one layer: they are independent of each other, while the next layer needs this one's
 *   output first. (H = heads x layers also works, but then the result is throughput, not latency.)
 * Attributes (all optional):
 *   q_lens, kv_lens  H integers each: the rows really used per head, when users differ. C and N in the tensor
 *                  shapes are then the largest ones. Unused rows are never loaded.   (default: C and N everywhere)
 *   block_keys     keys per K/V block                     (default: core_width)
 *   q_chunk        query rows per tile                    (default: C, i.e. q stays resident for the whole sweep)
 *   rows_per_gemm  query rows streamed per GEMM instruction (default: core_height, as GemmWS does)
 *   lookahead      1: issue order QK(j), PV(j-1), SWISH(j) so the array and the vector unit overlap inside one
 *                  tile; 0: QK(j), SWISH(j), PV(j) (serial, for comparison)          (default: 1)
 *
 * Tiling: one tile per (head, query chunk). The tile loads q once, sweeps all K/V blocks (each block is loaded
 * one block ahead of its use, i.e. double buffering) and keeps O in ACCUM. Tiles have core_id = -1, so the
 * scheduler spreads them round robin over the cores.
 *
 * ONNXim limits that shape this design:
 *   - one systolic array per core, so a "QK array + PV array" design is modelled as cores that time-share their
 *     array between QK and PV;
 *   - a SPAD address cannot be loaded twice inside a tile and SPAD space is not freed inside a tile, so every
 *     K/V block gets its own SPAD address: half of spad_size must hold q plus the whole K/V of one head. The
 *     SPAD size in the config is therefore not the design's SRAM size;
 *   - ACCUM addresses can be accumulated into (count_up), so O and the two score buffers are reused.
 *
 * Differences from the built-in Attention op (language path): K/V DRAM addresses use the key index of the block,
 * output rows use the query-chunk offset, ACCUM allocations use the full Cq x Bk size, q is not reloaded per
 * key block, and the softmax instructions are replaced by one SWISH.
 */
#include "Operation.h"

class HSTUAttention : public Operation {
 public:
  HSTUAttention(SimulationConfig config, Model* model, onnx::NodeProto& node_proto,
                uint32_t target_core = 0);
  void initialize_tiles(MappingTable& mapping_table) override;

 protected:
  void emit_tile_instructions(Tile* tile, uint32_t head, uint32_t q_offset, uint32_t q_rows);
  void emit_movin(Tile* tile, uint32_t operand, std::vector<uint32_t>& shape, uint32_t head,
                  uint32_t row_begin, uint32_t rows, addr_type spad_addr);
  void emit_qk(Tile* tile, uint32_t block, uint32_t q_rows);
  void emit_swish(Tile* tile, uint32_t block, uint32_t q_rows);
  void emit_pv(Tile* tile, uint32_t block, uint32_t q_rows);
  uint32_t keys_in_block(uint32_t block);

  /* shapes */
  std::vector<uint32_t> _q_shape;    // [H, C, D]
  std::vector<uint32_t> _kv_shape;   // [H, N, D]
  std::vector<uint32_t> _out_shape;  // [H, C, D]
  uint32_t _heads = 0;
  uint32_t _q_len = 0;
  uint32_t _kv_len = 0;                    // of the head whose tile is being emitted
  std::vector<uint32_t> _q_lens, _kv_lens;  // rows in use per head
  uint32_t _dk = 0;

  /* attributes */
  uint32_t _block_keys = 0;
  uint32_t _q_chunk = 0;
  uint32_t _rows_per_gemm = 0;
  bool _lookahead = true;

  /* per-tile on-chip layout, set by emit_tile_instructions */
  uint32_t _row_bytes = 0;   // one q/K/V row in SPAD, rounded up to dram_req_size
  uint32_t _num_blocks = 0;
  addr_type _sp_q = 0;
  addr_type _sp_k_base = 0;
  addr_type _sp_v_base = 0;
  addr_type _acc_o = 0;
  addr_type _acc_l[2] = {0, 0};
  uint32_t _o_units = 0;  // ACCUM allocation of O in dram_req_size units
  uint32_t _l_units = 0;  // ACCUM allocation of one score buffer in dram_req_size units
};
