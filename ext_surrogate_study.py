#!/usr/bin/env python3
"""Surrogate accuracy / additivity study on an LLM with GPTQ-quantized layers (PyTorch).

    python ext_surrogate_study.py --model opt125m
-> results_ext/llm_gptq/<model>/surrogate_study_B750.json
"""
import json, os, sys
model = sys.argv[sys.argv.index("--model") + 1]
sys.argv = ["ext_run.py", "--task", "llm", "--quant", "gptq", "--model", model, "--budgets", "0.75"]
import numpy as np
import ext_run as E
import v2_search as S
import v2_search_extra as S2
ev, bits, cost, gp, fi, test_score, _ = E.setup_llm()
S.BITS = np.array(bits, dtype=np.int64); S.BIT_IDX = {b: j for j, b in enumerate(bits)}
st = json.load(open(os.path.join(E.OUT, "model_stats.json")))
res = S2.surrogate_study(ev.score, cost, 0.75, float(st["score_top"]), np.array(st["delta"]), np.random.RandomState(0))
p = os.path.join(E.OUT, "surrogate_study_B750.json")
json.dump(res, open(p, "w"), indent=1)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, list)})
