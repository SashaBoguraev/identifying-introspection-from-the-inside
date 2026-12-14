#!/bin/bash
# Granular expansion (2026-10-24): the DAS-based results, which were computed at layers 38 / 42 / 46, at every layer
# from 34 to 50. Learns the missing character DAS subspaces (odd layers, dr-3000 and dr-1000), then runs the same
# evaluations at every layer: subspace transfer + gradient shares (4c/4d), self-DAS (5), writes (6c/6d) and the
# starvation push into the slot (8a). Waits for `run_dynamics_overnight.sh` (stage 1) to finish first.
# Jobs whose prerequisites (DAS subspaces at their layers) don't exist yet are skipped and retried; workers exit when
# nothing is left to claim. Resumable; a failed job is retried once, then left locked.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=scripts/explore_deft_raptor/dynamics.py
R=scripts/explore_deft_raptor/interp.py
OUT=results/explore_deft_raptor
LOGS=$OUT/logs
LOCKS=$OUT/locks_granular
mkdir -p "$LOGS" "$LOCKS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

until grep -q "all workers finished" "$LOGS/run_dynamics_overnight.log" 2>/dev/null; do sleep 120; done
echo "$(date '+%F %T') stage 1 finished; starting the granular expansion"

ODD=(35 37 39 41 43 45 47 49)
ALL="(34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50)"
JOBS=()
for L in "${ODD[@]}"; do JOBS+=("das:dr-3000_L$L" "das:dr-1000_L$L"); done
for L in 34 35 36 37 39 41 43 45 47 49 50; do JOBS+=("selfdas:gran_L$L"); done  # 38..48 even: stage 1's big_L* runs
JOBS+=(subspace:gran_a subspace:gran_b starve:gran_a starve:gran_b writes:gran_odd)

output() {  # the result file of a job
  case "$1" in
    das:*) echo "$OUT/interp_das_${1#das:}.pkl" ;;
    *) echo "$OUT/dynamics_${1%%:*}_${1#*:}.pkl" ;;
  esac
}

ready() {  # the DAS subspaces a job needs exist
  local need=()
  case "$1" in
    das:*) return 0 ;;
    selfdas:gran_L*) need=("${1#selfdas:gran_L}") ;;
    subspace:gran_a) need=(34 35 36 37 39 40 41) ;;
    subspace:gran_b) need=(43 44 45 47 48 49 50) ;;
    starve:gran_*) need=(34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50) ;;
    writes:gran_odd) for L in "${ODD[@]}"; do [ -f "$OUT/interp_das_dr-1000_L$L.pkl" ] || return 1; done; need=("${ODD[@]}") ;;
  esac
  for L in "${need[@]}"; do [ -f "$OUT/interp_das_dr-3000_L$L.pkl" ] || return 1; done
}

run_job() {  # gpu, job
  local gpu=$1 job=$2 exp=${2%%:*} tag=${2#*:}
  case "$job" in
    das:*) local src=${tag%_L*} layer=${tag#*_L}
           $PY $R das --gpus "$gpu" --quant none --set "source='$src'" "layer=$layer" --tag "$tag" >> "$LOGS/das_${tag}.log" 2>&1 ;;
    selfdas:gran_L*) $PY $D selfdas --gpus "$gpu" --quant none --tag "$tag" --set "layer=${tag#gran_L}" n_train_scenarios=32 n_eval_scenarios=24 \
                       "ranks=(2, 4, 8, 32)" "random_ranks=(8,)" >> "$LOGS/dynamics_selfdas_${tag}.log" 2>&1 ;;
    subspace:gran_a) $PY $D subspace --gpus "$gpu" --quant none --tag "$tag" --set "layers=(34, 35, 36, 37, 39, 40, 41)" >> "$LOGS/dynamics_subspace_${tag}.log" 2>&1 ;;
    subspace:gran_b) $PY $D subspace --gpus "$gpu" --quant none --tag "$tag" --set "layers=(43, 44, 45, 47, 48, 49, 50)" >> "$LOGS/dynamics_subspace_${tag}.log" 2>&1 ;;
    starve:gran_a) $PY $D starve --gpus "$gpu" --quant none --tag "$tag" --set "steps=(100, 500, 1000, 1500, 1700, 1900, 2100, 2300, 2500, 2900)" \
                     n_characters=32 "slot_layers=$ALL" "probe_steps=()" batch_size=2 >> "$LOGS/dynamics_starve_${tag}.log" 2>&1 ;;
    starve:gran_b) $PY $D starve --gpus "$gpu" --quant none --tag "$tag" --set "steps=(700, 1300, 1600, 1800, 2000, 2200, 2400, 2700, 3000, 4000)" \
                     n_characters=32 "slot_layers=$ALL" "probe_steps=()" batch_size=2 >> "$LOGS/dynamics_starve_${tag}.log" 2>&1 ;;
    writes:gran_odd) $PY $D writes --gpus "$gpu" --quant none --tag "$tag" --set "layers=(35, 37, 39, 41, 43, 45, 47, 49)" n_characters=32 n_pairs=8 \
                       >> "$LOGS/dynamics_writes_${tag}.log" 2>&1 ;;
  esac
}

worker() {
  local gpu=$1
  while true; do
    local open=0 claimed=0
    for job in "${JOBS[@]}"; do
      [ -f "$(output "$job")" ] && continue
      [ -d "$LOCKS/$job" ] && continue
      open=$((open + 1))
      ready "$job" || continue
      mkdir "$LOCKS/$job" 2>/dev/null || continue
      claimed=1
      local ok=0
      for attempt in 1 2; do
        echo "$(date '+%F %T') gpu $gpu: $job (attempt $attempt)"
        if run_job "$gpu" "$job"; then ok=1; break; fi
      done
      if [ $ok = 1 ]; then rmdir "$LOCKS/$job"; echo "$(date '+%F %T') gpu $gpu: $job done"; else echo "$(date '+%F %T') gpu $gpu: $job FAILED (left locked)"; fi
      break  # rescan from the top: earlier jobs may have become ready
    done
    [ $open = 0 ] && break
    [ $claimed = 0 ] && sleep 60
  done
  echo "$(date '+%F %T') gpu $gpu: worker finished"
}

for gpu in 0 1 2 3; do worker "$gpu" & done
wait
echo "$(date '+%F %T') all workers finished"
