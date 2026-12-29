#!/bin/sh
# All repair experiments on one GPU (written for a free Colab T4). Run from the repo root.
R=results/repair; E=experiments/repair; Q=Qwen/Qwen2.5
[ -f $R/calib_1.5b.json ] || python $E/calibrate.py $Q-1.5B-Instruct $R/calib_1.5b.json 256 --sample
[ -f $R/runtime_1.5b_4bit.json ] || python $E/runtime.py $Q-1.5B-Instruct 4 $R/runtime_1.5b_4bit.json 0.2 6
python $E/runtime.py $Q-1.5B-Instruct 3 $R/runtime_1.5b.json 0.2 6
python $E/overload.py $Q-1.5B-Instruct 3 $R/overload_1.5b.json 16
PROMPTS=30 python $E/calibrate.py $Q-3B-Instruct $R/calib_3b.json 256
PROMPTS=30 python $E/calibrate.py $Q-0.5B-Instruct $R/calib_0.5b.json 256
python $E/hold.py $R/calib_1.5b.json $R/overload_1.5b.json $R/hold_1.5b.json
echo ALL DONE
