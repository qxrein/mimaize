#!/usr/bin/env bash
# Revision experiments (RTX 3050): new baselines, ablations, surrogate study, sensitivity, budget curves,
# and final GPTQ evaluation of the new methods. Sequential and resumable (finished runs are skipped).
set -u
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
export TOKENIZERS_PARALLELISM=false
L=results_ext/logs; mkdir -p $L
exec 9>$L/revision_rtx.lock
flock -n 9 || { echo "run_revision_rtx.sh is already running"; exit 1; }  # never two copies at once
echo "start $(date '+%F %T')" >> $L/revision_rtx_starts.log
declare -A NL=([opt125m]=72 [opt350m]=144 [qwen0.5b]=168 [llama3.2-1b]=112)
NEW="ga_seed cmaes_seed sa_ga ma_ga bo_ts bo_gp itmckp"
ABL="abc_v2_hc abc_v2_noshare abc_v2_fisher abc_v2_nolearn abc_v2_noknap abc_v2_noscreen"
SENS="abc_v2@N=6 abc_v2@N=24 abc_v2@K=1 abc_v2@K=3 abc_v2@K=12 abc_v2@limit=3 abc_v2@limit=12 abc_v2@alpha=0.1 abc_v2@alpha=10.0 abc_v2@init_noise=0.25 abc_v2@init_noise=1.0"
S5="0 1 2 3 4"

# 1) LLMs: new baselines + ablations, GPTQ-aware search, 5 seeds (same budget E = 2L+201 as before)
for m in opt125m qwen0.5b opt350m llama3.2-1b; do
  E=$(( 2 * ${NL[$m]} + 201 ))
  $PY -u ext_run.py --task llm --quant gptq --model $m --budgets 0.75 --seeds $S5 --methods $NEW $ABL --evals $E >> $L/rev_llm_$m.log 2>&1
done
# 2) final sequential GPTQ + WikiText-2 (ctx 2048) for the configurations selected by the new methods
for m in opt125m qwen0.5b opt350m llama3.2-1b; do
  $PY -u ext_gptq.py --model $m --alloc_src llm_gptq --seqlen 2048 --allocs $NEW abc_v2_hc abc_v2_fisher >> $L/rev_gptq_final_$m.log 2>&1
done
# 3) ImageNet (ILSVRC-2012 val): ResNet-18 everything, MobileNetV2 baselines + colony ablations
$PY -u ext_run.py --task imagenet --imagenet_set val --model resnet18 --budgets 0.5 --seeds $S5 --methods $NEW $ABL --evals 300 >> $L/rev_imagenet_resnet18.log 2>&1
$PY -u ext_run.py --task imagenet --imagenet_set val --model mobilenetv2 --budgets 0.6 --seeds $S5 --methods $NEW abc_v2_hc abc_v2_noshare abc_v2_fisher --evals 300 >> $L/rev_imagenet_mobilenetv2.log 2>&1
# 4) surrogate accuracy / additivity
for m in opt125m llama3.2-1b; do $PY -u ext_surrogate_study.py --model $m >> $L/rev_surrogate_$m.log 2>&1; done
# 5) hyper-parameter sensitivity (OPT-125M)
$PY -u ext_run.py --task llm --quant gptq --model opt125m --budgets 0.75 --seeds $S5 --methods $SENS --evals 345 >> $L/rev_sens_opt125m.log 2>&1
# 6) evaluation-budget curves: twice the search budget (OPT-350M), anytime traces give E/2, E and 2E
$PY -u ext_run.py --task llm --quant gptq --model opt350m --budgets 0.75 --seeds 0 1 2 --methods abc_v2 itmckp sa_ga bo_ts ga_seed --evals 689 --runs_file runs_2E.jsonl >> $L/rev_budget_opt350m.log 2>&1
echo "REVISION RTX DONE" >> $L/pipeline.log
