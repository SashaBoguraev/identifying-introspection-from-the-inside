#!/usr/bin/env bash
# The n=100 battery with prospective + forced-answer confidence, detached from any session:
#   GPU 0 = self framing, GPU 1 = third person, then the analysis once both are done.
# Phase 1: the characters the first n=100 run never reached (all tasks, new confidence conditions included).
# Phase 2: decision + forced + prospective for the characters it did finish (merged by trial in the analysis).
#   setsid nohup bash scripts/explore_deft_raptor/oneoff/battery100_driver.sh > results/explore_deft_raptor/logs/battery100_driver.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
S=scripts/explore_deft_raptor/oneoff
R=results/explore_deft_raptor
run() {  # gpu framing first_done
  local g=$1 fr=$2 k=$3
  $PY $S/battery_pilot.py --gpu $g --framing $fr --tasks decision,forced,prospective,direction,report \
    --first-character $k --n-characters $((100 - k)) --out $R/battery100_${fr}_$k.pkl > $R/logs/battery100_${fr}_$k.log 2>&1
  echo "$(date) $fr phase 1 exit $?"
  $PY $S/battery_pilot.py --gpu $g --framing $fr --tasks decision,forced,prospective \
    --first-character 0 --n-characters $k --out $R/battery100conf_${fr}_0.pkl > $R/logs/battery100conf_${fr}_0.log 2>&1
  echo "$(date) $fr phase 2 exit $?"
}
echo "$(date) start"
run 0 imagine 58 &
run 1 third 57 &
wait
echo "$(date) analysis"
$PY $S/battery_analysis.py > $R/logs/battery100_analysis.log 2>&1
echo "$(date) analysis exit $?"
