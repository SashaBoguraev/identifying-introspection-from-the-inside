#!/usr/bin/env bash
# Waits for the 2-character pilot (PIDs 43192/43193), runs its analysis (for review only), and launches the full
# driver if both pilot runs finished without a traceback.
cd "$(dirname "$0")/../../.."
L=results/explore_deft_raptor/logs
R=results/explore_deft_raptor
while kill -0 43192 2>/dev/null || kill -0 43193 2>/dev/null; do sleep 30; done
.venv/bin/python scripts/explore_deft_raptor/oneoff/battery_analysis.py --files $R/batteryx_pilot_{imagine,third}.pkl \
  --conf-files $R/batteryx_pilot_{imagine,third}.pkl --out $R/batteryx_pilot_analysis.pkl > $L/batteryx_pilot_analysis.log 2>&1
echo "$(date) pilot analysis exit $?"
if [ "$(grep -l 'done ->' $L/batteryx_pilot_imagine.log $L/batteryx_pilot_third.log | wc -l)" = 2 ] && ! grep -q Traceback $L/batteryx_pilot_imagine.log $L/batteryx_pilot_third.log; then
  echo "$(date) pilot runs ok, launching driver"
  exec bash scripts/explore_deft_raptor/oneoff/battery100_driver.sh > $L/battery100_driver.log 2>&1
else
  echo "$(date) pilot runs FAILED, driver not launched"
fi
