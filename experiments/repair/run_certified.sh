#!/bin/sh
# Real-time runs with window and start-up delay from the schedulability test (needs the calibration files).
R=results/repair; E=experiments/repair; Q=Qwen/Qwen2.5
python $E/runtime.py $Q-0.5B-Instruct 4 $R/certified_0.5b.json 0.2 10 --certify $R/calib_0.5b.json
python $E/runtime.py $Q-1.5B-Instruct 4 $R/certified_1.5b.json 0.3 6 --certify $R/calib_1.5b.json
echo CERT DONE
