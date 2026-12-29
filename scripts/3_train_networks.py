"""Trains the networks of Tables 16, 19 and 20, and two with other loss weights (Section 4.5.2), with all 251 load cases.

python scripts/3_train_networks.py                 all networks
python scripts/3_train_networks.py gbld null       selected networks
"""
import json
import os
import sys

from _paths import NETWORKS
from nofm import mechanics, network

# name: (k_GB, weight of the Griffith term, weight of the slope term)
SETTINGS = {
    "null": (0.0, 0.1, 0.1),
    "gbld": (0.5, 0.1, 0.1),
    "gbld_no_physics": (0.5, 0.0, 0.0),
    "gbld_griffith_only": (0.5, 0.1, 0.0),
    "gbld_slope_only": (0.5, 0.0, 0.1),
    "gbld_weights_0.01": (0.5, 0.01, 0.01),
    "gbld_weights_1": (0.5, 1.0, 1.0),
}

for name in sys.argv[1:] or SETTINGS:
    k_gb, griffith, slope = SETTINGS[name]
    cases = mechanics.load_cases()
    x, y = network.make_labels(k_gb, cases)
    params, norm, metrics, history = network.train(x, y, weight_griffith=griffith, weight_slope=slope)
    metrics.update(k_GB=k_gb, weight_griffith=griffith, weight_slope=slope)
    metrics.update(network.path_errors(params, norm, k_gb, cases))
    metrics.update(network.life_errors(params, norm, k_gb, cases))
    network.save(os.path.join(NETWORKS, name + ".npz"), params, norm, history)
    with open(os.path.join(NETWORKS, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    print(name, metrics, flush=True)
