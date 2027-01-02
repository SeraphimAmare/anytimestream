#!/bin/sh
R=results/repair; E=experiments/repair; Q=Qwen/Qwen2.5
[ -f $R/conformal_run_0.5b.json ] || python $E/runtime.py $Q-0.5B-Instruct 4 $R/conformal_run_0.5b.json 0.2 40 --conformal 0.1
[ -f $R/conformal_run_1.5b.json ] || python $E/runtime.py $Q-1.5B-Instruct 4 $R/conformal_run_1.5b.json 0.3 40 --conformal 0.1
echo CONFORMAL DONE
