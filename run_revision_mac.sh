#!/usr/bin/env bash
# Revision experiments (Mac, TensorFlow): CIFAR new baselines/ablations, sensitivity, budget curves,
# surrogate study. Sequential and resumable.
set -u
cd "$(dirname "$0")"
PY=.venv-tf/bin/python
export TF_CPP_MIN_LOG_LEVEL=2
L=results_v2/logs
NEW="ga_seed cmaes_seed sa_ga ma_ga bo_ts bo_gp itmckp abc_v2_fisher abc_v2_hc abc_v2_noshare"
SENS="abc_v2@N=6 abc_v2@N=24 abc_v2@K=1 abc_v2@K=3 abc_v2@K=12 abc_v2@limit=3 abc_v2@limit=12 abc_v2@alpha=0.1 abc_v2@alpha=10.0 abc_v2@init_noise=0.25 abc_v2@init_noise=1.0"
S10="0 1 2 3 4 5 6 7 8 9"
for job in "mobilenetv2 cifar10 cpu" "resnet20 cifar100 gpu" "mobilenetv2 cifar100 cpu" "resnet20 cifar10 gpu"; do
  set -- $job
  $PY -u v2_run.py --backbone $1 --dataset $2 --budgets 0.25 --seeds $S10 --methods $NEW --evals 300 --device $3 >> $L/rev_$1_$2.log 2>&1
done
$PY -u v2_run.py --backbone mobilenetv2 --dataset cifar10 --budgets 0.25 --seeds 0 1 2 3 4 --methods $SENS --evals 300 --device cpu >> $L/rev_sens_mobilenetv2_cifar10.log 2>&1
$PY -u v2_run.py --backbone mobilenetv2 --dataset cifar10 --budgets 0.25 --seeds 0 1 2 3 4 --methods abc_v2 itmckp sa_ga bo_ts ga_seed --evals 600 --device cpu --out runs_2E.jsonl >> $L/rev_budget_mobilenetv2_cifar10.log 2>&1
$PY -u v2_surrogate_study.py --backbone mobilenetv2 --dataset cifar10 --budget 0.25 --device cpu >> $L/rev_surrogate.log 2>&1
$PY -u v2_surrogate_study.py --backbone resnet20 --dataset cifar100 --budget 0.25 --device gpu >> $L/rev_surrogate.log 2>&1
echo "REVISION MAC DONE" >> $L/pipeline.log
