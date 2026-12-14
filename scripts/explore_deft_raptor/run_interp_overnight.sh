#!/bin/bash
# The full interp run, across 4 GPUs (resumable: rerunning skips finished work and continues partial checkpoints).
#   GPU 0: patch (dr-1000), then probe, then DAS jobs
#   GPU 1: patch (dr-3000), then DAS jobs
#   GPUs 2, 3: DAS jobs
# DAS jobs are (adapter, layer) pairs for layers 30..62 (every other), ordered coarse to fine so that partial results
# already span the range. Workers claim jobs with a lock directory; a job that fails twice is released for another
# worker, and every worker makes two passes over the list.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
R=scripts/explore_deft_raptor/interp.py
OUT=results/explore_deft_raptor
LOGS=$OUT/logs
LOCKS=$OUT/locks
mkdir -p "$LOGS" "$LOCKS"

JOBS=()
for L in 46 30 62 38 54 34 42 50 58 32 36 40 44 48 52 56 60; do
  for SRC in dr-3000 dr-1000; do JOBS+=("${SRC}_L${L}"); done
done

das_worker() {
  local gpu=$1
  for pass in 1 2; do
    for job in "${JOBS[@]}"; do
      local src=${job%_L*} layer=${job#*_L}
      [ -f "$OUT/interp_das_${job}.pkl" ] && continue
      mkdir "$LOCKS/$job" 2>/dev/null || continue
      local ok=0
      for attempt in 1 2; do
        echo "$(date '+%F %T') gpu $gpu: das $job (pass $pass, attempt $attempt)"
        if $PY $R das --gpus "$gpu" --quant none --set "source='$src'" "layer=$layer" --tag "$job" >> "$LOGS/das_${job}.log" 2>&1; then ok=1; break; fi
      done
      if [ $ok = 1 ]; then echo "$(date '+%F %T') gpu $gpu: das $job done"; else echo "$(date '+%F %T') gpu $gpu: das $job FAILED"; fi
      rmdir "$LOCKS/$job"
    done
  done
  echo "$(date '+%F %T') gpu $gpu: worker finished"
}

(
  $PY $R patch --gpus 0 --quant none --set "sources=('dr-1000',)" --tag dr-1000 >> "$LOGS/patch_dr-1000.log" 2>&1; echo "$(date '+%F %T') gpu 0: patch dr-1000 exit $?"
  $PY $R probe --gpus 0 --quant none >> "$LOGS/probe.log" 2>&1; echo "$(date '+%F %T') gpu 0: probe exit $?"
  das_worker 0
) &
(
  $PY $R patch --gpus 1 --quant none --set "sources=('dr-3000',)" --tag dr-3000 >> "$LOGS/patch_dr-3000.log" 2>&1; echo "$(date '+%F %T') gpu 1: patch dr-3000 exit $?"
  das_worker 1
) &
das_worker 2 &
das_worker 3 &
wait
echo "$(date '+%F %T') all done"
