#!/bin/sh
# All repair experiments on one GPU (written for a free Colab T4). Run from the repo root.
R=results/repair; E=experiments/repair; Q=Qwen/Qwen2.5
while pgrep -f calibrate.py >/dev/null; do sleep 2; done
[ -f $R/calib_1.5b.json ] || python $E/calibrate.py $Q-1.5B-Instruct $R/calib_1.5b.json 256 --sample
python $E/runtime.py $Q-1.5B-Instruct 3 $R/runtime_1.5b.json 0.2 8        # timing runs get the GPU alone
python $E/overload.py $Q-1.5B-Instruct 3 $R/overload_1.5b.json 20 > overload.log 2>&1 &
python $E/gsm8k.py $Q-1.5B-Instruct 3 $R/gsm8k_1.5b.json 60 > gsm8k.log 2>&1 &
wait
python $E/calibrate.py $Q-3B-Instruct $R/calib_3b.json 256
python $E/runtime.py $Q-3B-Instruct 3 $R/runtime_3b.json 0.2 8
python $E/calibrate.py $Q-0.5B-Instruct $R/calib_0.5b.json 256
echo ALL DONE
