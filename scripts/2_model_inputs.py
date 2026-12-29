"""Collects the finite-element results that enter the crack-growth model in data/model_inputs.json.

stress_range      elastic stress range on the weld plane divided by the nominal range, 145 mm link, 10 to 25 % of the MBL
residual_stress   stress after unloading to 2 % of the MBL minus the elastic stress at 2 % (MPa), for links that are proof
                  loaded from the estimated shape before proof loading
residual_stress_standard_shape   the same for links that are proof loaded from the standard shape (sensitivity)
zone_fields       amplitudes of the weld model per MPa of stress range, mean over the eight stress levels:
                  eps_eq equivalent strain, sig_loc equivalent stress, S22 axial stress, LE22 axial strain
"""
import json
import os

import numpy as np

from _paths import DATA
from nofm.mechanics import breaking_stress
from nofm.weld_zones import ZONES

with open(os.path.join(DATA, "link_model", "profiles.json"), encoding="utf-8") as f:
    profiles = json.load(f)
depth = np.linspace(0, 0.5, 60)
elastic_depth = np.array(profiles["D145_elastic"]["depth_ratio"])
elastic_range = np.array(profiles["D145_elastic"]["weld_range"])


def residual(run):
    p = profiles[run]
    y = np.array(p["depth_ratio"])
    load_part = 0.02 * breaking_stress(p["diameter_mm"]) * np.interp(y, elastic_depth, elastic_range)
    return np.interp(depth, y, np.array(p["weld_stress"]) - load_part).tolist()


fields = {zone: {"eps_eq": [], "sig_loc": [], "S22": [], "LE22": []} for zone in ZONES}
for maximum in range(140, 281, 20):
    with open(os.path.join(DATA, "weld_model", "weld_%d_base.json" % maximum), encoding="utf-8") as f:
        level = json.load(f)
    for zone in ZONES:
        for short, name in (("eps_eq", "strain_amplitude_equivalent"), ("sig_loc", "stress_amplitude_mises"),
                            ("S22", "stress_amplitude_axial"), ("LE22", "strain_amplitude_axial")):
            fields[zone][short].append(level[zone][name] / (maximum / 2))

inputs = {
    "depth_ratio": depth.tolist(),
    "stress_range": np.interp(depth, elastic_depth, elastic_range).tolist(),
    "residual_stress": {"76": residual("D76_coarse_damped"), "114": residual("D114"), "142": residual("D142_coarse"),
                        "171": residual("D171")},
    "residual_stress_standard_shape": {"76": residual("D76_standard"), "171": residual("D171_standard")},
    "zone_fields": {zone: {k: float(np.mean(v)) for k, v in f.items()} for zone, f in fields.items()},
}
with open(os.path.join(DATA, "model_inputs.json"), "w", encoding="utf-8") as f:
    json.dump(inputs, f, indent=1)
print("data/model_inputs.json written")
