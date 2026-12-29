"""Leave-out study of Table 21: one stress range, one diameter or one mean load is removed from the training.

python scripts/4_leave_out.py                      all 15 cases
python scripts/4_leave_out.py range_40 mean_12     selected cases
"""
import json
import os
import sys

import numpy as np

from _paths import LEFT_OUT
from nofm import mechanics, network

STUDY = {"range_%d" % s: (1, s) for s in mechanics.STRESS_RANGES}
STUDY["diameter_140"] = (0, 140.0)
STUDY["mean_12"] = (2, 0.12)

for name in sys.argv[1:] or STUDY:
    column, value = STUDY[name]
    cases = mechanics.load_cases()
    used = [c for c in cases if c[column] != value]
    left_out = [c for c in cases if c[column] == value]
    params, norm, metrics, _ = network.train(*network.make_labels(0.5, used), steps=3000)
    x, y = network.make_labels(0.5, left_out, seed=7)
    error = network.predict(params, x, norm)[:, 0] - y[:, 0]
    metrics["left_out_cases"] = len(left_out)
    metrics["left_out_rmse"] = float(np.sqrt((error ** 2).mean()))
    metrics.update(network.path_errors(params, norm, 0.5, left_out))
    metrics.update(network.life_errors(params, norm, 0.5, left_out))
    with open(os.path.join(LEFT_OUT, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    print(name, metrics["left_out_rmse"], metrics["slope_mean"], metrics["life_rms"], metrics["life_max"], flush=True)
