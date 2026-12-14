#!/bin/bash
# Overnight scale-up of the dynamics results (2026-10-24): more layers and more examples for the thinner claims.
# 4 GPU workers claim jobs with a lock directory (resumable: a rerun skips finished jobs and continues partial ones;
# a failed job is retried once). Outputs: results/explore_deft_raptor/dynamics_<experiment>_<tag>.pkl.
#   selfdas  big_L{38..48}  self-DAS 2x2 with 32 train / 24 held-out novel scenarios, ranks 1/2/4/8/32
#   starve   big_{a,b}      gradient starvation at all 20 checkpoints, 32 characters, slot layers 38..48, step probe at
#                           9 checkpoints with 3 step sizes and 4 random directions
#   checkpoints abl32_{a,b} ablation curves (adapter off <= L) with 32 characters at all 20 checkpoints
#   collapse p32_split{38,46}  the early/late decomposition with the split at layer 38 and 46
#   writes   fine           writes into the slot / shortcut subspaces at layers 30..56 (every 2), 32 characters
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=scripts/explore_deft_raptor/dynamics.py
OUT=results/explore_deft_raptor
LOGS=$OUT/logs
LOCKS=$OUT/locks_overnight2
mkdir -p "$LOGS" "$LOCKS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

JOBS=(selfdas:big_L42 selfdas:big_L46 selfdas:big_L38 selfdas:big_L44 starve:big_a starve:big_b selfdas:big_L40 selfdas:big_L48
      checkpoints:abl32_a checkpoints:abl32_b collapse:p32_split38 collapse:p32_split46 writes:fine)

STARVE_COMMON=(n_characters=32 "slot_layers=(38, 40, 42, 44, 46, 48)" "probe_steps=(1300, 1500, 1600, 1800, 2000, 2200, 2500, 3000, 4000)"
               "rhos=(0.003, 0.01, 0.03)" n_random=4 batch_size=2)
ABL_COMMON=(n_characters=32 "probe_layers=()" "patch_steps=()")

job_args() {  # the --set arguments of one job
  case "$1" in
    selfdas:big_L*) echo "layer=${1#selfdas:big_L}"; echo n_train_scenarios=32; echo n_eval_scenarios=24; echo "ranks=(1, 2, 4, 8, 32)"; echo "random_ranks=(8,)" ;;
    starve:big_a) printf '%s\n' "steps=(100, 500, 1000, 1500, 1700, 1900, 2100, 2300, 2500, 2900)" "${STARVE_COMMON[@]}" ;;
    starve:big_b) printf '%s\n' "steps=(700, 1300, 1600, 1800, 2000, 2200, 2400, 2700, 3000, 4000)" "${STARVE_COMMON[@]}" ;;
    checkpoints:abl32_a) printf '%s\n' "steps=(100, 500, 700, 1000, 1300, 1500, 1600, 1700, 1800, 1900)" "${ABL_COMMON[@]}" ;;
    checkpoints:abl32_b) printf '%s\n' "steps=(2000, 2100, 2200, 2300, 2400, 2500, 2700, 2900, 3000, 4000)" "${ABL_COMMON[@]}" ;;
    collapse:p32_split38) printf '%s\n' split=38 n_pairs=32 ;;
    collapse:p32_split46) printf '%s\n' split=46 n_pairs=32 ;;
    writes:fine) printf '%s\n' "layers=(30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56)" n_characters=32 n_pairs=8 ;;
  esac
}

worker() {
  local gpu=$1
  for job in "${JOBS[@]}"; do
    local exp=${job%%:*} tag=${job#*:}
    [ -f "$OUT/dynamics_${exp}_${tag}.pkl" ] && continue
    mkdir "$LOCKS/$job" 2>/dev/null || continue
    mapfile -t args < <(job_args "$job")
    local ok=0
    for attempt in 1 2; do
      echo "$(date '+%F %T') gpu $gpu: $job (attempt $attempt)"
      if $PY $D "$exp" --gpus "$gpu" --quant none --tag "$tag" --set "${args[@]}" >> "$LOGS/dynamics_${exp}_${tag}.log" 2>&1; then ok=1; break; fi
    done
    if [ $ok = 1 ]; then echo "$(date '+%F %T') gpu $gpu: $job done"; else echo "$(date '+%F %T') gpu $gpu: $job FAILED"; fi
  done
  echo "$(date '+%F %T') gpu $gpu: worker finished"
}

for gpu in 0 1 2 3; do worker "$gpu" & done
wait
echo "$(date '+%F %T') all workers finished"
