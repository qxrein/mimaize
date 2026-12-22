#!/usr/bin/env python3
"""Surrogate accuracy / additivity study on a CIFAR model (TensorFlow).

    python v2_surrogate_study.py --backbone mobilenetv2 --dataset cifar10 --budget 0.25 --device cpu
-> results_v2/<bb>/<ds>/surrogate_study_B<budget>.json
"""
import argparse, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True); ap.add_argument("--dataset", required=True)
ap.add_argument("--budget", type=float, default=0.25); ap.add_argument("--device", default="cpu")
args = ap.parse_args()
import numpy as np
import tensorflow as tf
if args.device == "cpu":
    tf.config.set_visible_devices([], "GPU")
import abc_q_core as q
import v2_search_extra as S2
from v2_engine import FastEvaluator
q.BACKBONE, q.DATASET = args.backbone, args.dataset
q.NUM_CLASSES = 100 if args.dataset == "cifar100" else 10
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2", args.backbone, args.dataset)
cfg = q.get_experiment_config(); data = q.load_dataset_splits(cfg)
model = q.build_model(); model.load_weights(os.path.join(OUT, "float.weights.h5"))
ev = FastEvaluator(model, data["x_calib"], data["y_calib"], data["x_test"], data["y_test"])
st = json.load(open(os.path.join(OUT, "model_stats.json")))
res = S2.surrogate_study(ev.calib_acc, ev.layer_costs(), args.budget, float(st["acc8"]), np.array(st["delta"]),
                         np.random.RandomState(0))
p = os.path.join(OUT, f"surrogate_study_B{int(round(args.budget * 1000)):03d}.json")
json.dump(res, open(p, "w"), indent=1)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, list)})
