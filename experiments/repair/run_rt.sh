#!/bin/sh
# Real-time runs, each alone on the GPU, after the main chain.
R=results/repair; E=experiments/repair; Q=Qwen/Qwen2.5
until grep -q "ALL DONE" all.log; do sleep 3; done
python $E/runtime.py $Q-1.5B-Instruct 3 $R/runtime_1.5b.json 0.2 8
python $E/runtime.py $Q-1.5B-Instruct 4 $R/runtime_1.5b_4bit.json 0.2 8
echo RT DONE
