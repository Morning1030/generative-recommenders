#!/bin/bash
# Wait until nobody else uses the GPU, then check the K/V cache on the GPU, measure the
# copy rate and run six K/V settings three times each: K/V on the GPU, recompute
# (KV_MAX_GB=0), and K/V in host memory without/with prefetch and without/with
# pre-allocated memory (KV_PREALLOC_GB). Never touches other people's processes.
#
#   conda activate dlrm_py311
#   nohup bash kv_tools/run_g1.sh > ~/g1_summary.txt 2>&1 &
#
# To continue an interrupted set, start it again with OUT=<its folder>: runs listed in
# done.txt (exit 0, GPU not shared) are skipped.
#
# To run only some settings: SETS="gpu 0 0 0;host 0 25 0" (store prefetch cap pool, ; between).
#
# shared=1 means somebody else used the GPU during that run: do not use its speed.
# pin_slow / pin_ms: pinned allocations over 1 ms, and the time of all of them, in the official run.
IDLE=${IDLE:-10}    # idle checks in a row before starting
STEP=${STEP:-60}    # seconds between those checks
OUT=${OUT:-$HOME/g1_$(date +%m%d_%H%M)}
POOL=${POOL:-28}    # GiB of pre-allocated host memory; the 2,092 requests need 25
SETS=${SETS:-"gpu 0 25 0;gpu 0 0 0;host 0 25 0;host 0 25 $POOL;host 1 25 0;host 1 25 $POOL"}

OTHER_MB=${OTHER_MB:-0}   # ignore other people's processes up to this total while they compute nothing
LIMIT=${LIMIT:-1200}      # seconds before a run is stopped (one run takes about 5 minutes)

gpu_pids() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr -d ','; }
others() {          # "pid MiB user" of the GPU processes that belong to somebody else
  local p mem u
  gpu_pids | while read -r p mem; do
    u=$(ps -o user= -p "$p")
    [ "$u" = "$USER" ] && continue
    # no owner: either it just ended (ignore), or it runs where ps cannot see it
    [ -z "$u" ] && { sleep 1; gpu_pids | grep -q "^$p " || continue; }
    echo "$p $mem ${u:-unknown}"
  done
}
busy() {            # true if somebody else's process may disturb a run
  local list; list=$(others)
  [ -z "$list" ] && return 1
  [ "$(awk '{s += $2} END {print s + 0}' <<< "$list")" -gt "$OTHER_MB" ] && return 0
  # Small processes only: busy unless pmon lists every one of them with no GPU use.
  nvidia-smi pmon -c 1 -s u 2>/dev/null | awk -v pids="$(cut -d' ' -f1 <<< "$list" | tr '\n' ' ')" '
    !/^#/ && ($4 == "-" || $4 == "0") {idle[$2] = 1}
    END {n = split(pids, p, " "); for (i = 1; i <= n; i++) if (!(p[i] in idle)) exit 0; exit 1}'
}
wait_idle() {
  local n=0 told=""
  while [ "$n" -lt "$IDLE" ]; do
    if busy; then
      n=0
      [ -z "$told" ] && { echo "$(date +%T) waiting for (pid MiB user): $(others | paste -sd';')"; told=1; }
    else
      n=$((n + 1))
    fi
    sleep "$STEP"
  done
}
watched() {         # run a command, log to $1, report whether the GPU was shared
  local log=$1 shared=0 pid code; shift
  timeout -k 10 "$LIMIT" "$@" > "$log" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    busy && shared=1
    sleep "${POLL:-2}"
  done
  wait "$pid"; code=$?
  echo "$(date +%T) $(basename "$log") exit=$code shared=$shared$([ "$code" = 124 ] && echo " (stopped after $LIMIT s)")"
  [ "$code" = 0 ] && [ "$shared" = 0 ]
}

cd "$(dirname "$0")/.." || exit 1
mkdir -p "$OUT"
echo "commit $(git rev-parse --short HEAD), logs in $OUT, waiting for an idle GPU"
wait_idle
echo "host memory available: $(free -g | awk '/^Mem/ {print $7}') GiB"

watched "$OUT/unit_test.log" python kv_tools/kv_host_test.py
tail -1 "$OUT/unit_test.log"
grep -q "ALL PASSED" "$OUT/unit_test.log" || { echo "unit test failed, stopping"; exit 1; }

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

IFS=';' read -ra sets <<< "$SETS"
for i in 1 2 3; do
  for s in "${sets[@]}"; do
    read -r st pf cap pool <<< "$s"
    log="$OUT/${st}_pf${pf}_cap${cap}_pool${pool}_$i.log"
    [ "$cap" = 0 ] && log="$OUT/recompute_$i.log"   # valid after the fix of 12-22; older ones still copied K/V
    grep -qsx "$(basename "$log")" "$OUT/done.txt" && continue
    busy && wait_idle
    watched "$log" env KV_STORE="$st" KV_PREFETCH="$pf" KV_MAX_GB="$cap" KV_PREALLOC_GB="$pool" \
      python generative_recommenders/dlrm_v3/inference/main.py --dataset sampled-streaming-100b \
      && basename "$log" >> "$OUT/done.txt"
    echo "    $(grep -aoE 'kv-cache hit=[0-9]+|pin_slow=[0-9]+|pin_ms=[0-9]+|pool_misses=[0-9]+|Server qps=[0-9.]+' "$log" | tr '\n' ' ')"
  done
done
echo "all done"
