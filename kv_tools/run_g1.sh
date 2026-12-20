#!/bin/bash
# Wait until nobody else uses the GPU, then measure the copy rate and run four K/V
# settings three times each: K/V on the GPU, recompute (KV_MAX_GB=0), K/V in host
# memory without and with prefetch. Never touches other people's processes.
#
#   conda activate dlrm_py311
#   nohup bash kv_tools/run_g1.sh > ~/g1_summary.txt 2>&1 &
#
# shared=1 means somebody else used the GPU during that run: do not use its speed.
IDLE=${IDLE:-10}    # idle checks in a row before starting
STEP=${STEP:-60}    # seconds between those checks
OUT=${OUT:-$HOME/g1_$(date +%m%d_%H%M)}

others() {          # GPU processes that belong to somebody else
  local p
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    [ "$(ps -o user= -p "$p")" = "$USER" ] || echo "$p"
  done
}
wait_idle() {
  local n=0
  while [ "$n" -lt "$IDLE" ]; do
    if [ -z "$(others)" ]; then n=$((n + 1)); else n=0; fi
    sleep "$STEP"
  done
}
watched() {         # run a command, log to $1, report whether the GPU was shared
  local log=$1 shared=0 pid; shift
  "$@" > "$log" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    [ -n "$(others)" ] && shared=1
    sleep "${POLL:-2}"
  done
  wait "$pid"
  echo "$(date +%T) $(basename "$log") exit=$? shared=$shared"
}

cd "$(dirname "$0")/.." || exit 1
mkdir -p "$OUT"
echo "commit $(git rev-parse --short HEAD), logs in $OUT, waiting for an idle GPU"
wait_idle

cat > "$OUT/copy_rate.py" <<'PY'
import time

import torch

h = torch.zeros(2**30, dtype=torch.uint8).pin_memory()
g = torch.zeros(2**30, dtype=torch.uint8, device="cuda")
for name, dst, src in (("CPU to GPU", g, h), ("GPU to CPU", h, g)):
    dst.copy_(src)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    print(f"{name}: {20 * 2**30 / 1e9 / (time.perf_counter() - t):.1f} GB/s")
PY
watched "$OUT/copy_rate.log" python "$OUT/copy_rate.py"
cat "$OUT/copy_rate.log"

for i in 1 2 3; do
  for s in "gpu 0 25" "gpu 0 0" "host 0 25" "host 1 25"; do
    read -r st pf cap <<< "$s"
    log="$OUT/${st}_pf${pf}_cap${cap}_$i.log"
    [ -n "$(others)" ] && wait_idle
    watched "$log" env KV_STORE="$st" KV_PREFETCH="$pf" KV_MAX_GB="$cap" \
      python generative_recommenders/dlrm_v3/inference/main.py --dataset sampled-streaming-100b
    echo "    $(grep -aoE 'kv-cache hit=[0-9]+|Server qps=[0-9.]+' "$log" | tr '\n' ' ')"
  done
done
echo "all done"
