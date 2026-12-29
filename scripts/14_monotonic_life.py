"""Checks whether the life from NOFM decreases with every step of the stress range.

For every diameter and mean load of the training load cases and for the ten zones, the stress range is increased in steps
of 1 MPa between the lowest and the highest value of the training. Steps with a non-decreasing life are counted.
Output: results/monotonic_life.json.
"""
import json
import os

import numpy as np

from _paths import NETWORKS, RESULTS
from nofm import mechanics as mech
from nofm import network as net
from nofm.weld_zones import ZONES

limits = {}
for diameter, stress_range, mean in mech.load_cases():
    limits.setdefault((diameter, mean), []).append(stress_range)

result = {}
for name in ("null", "gbld"):
    params, norm = net.load(os.path.join(NETWORKS, name + ".npz"))
    steps = failed = 0
    smallest = np.inf          # smallest decrease of log10(life) divided by the increase of log10(stress range)
    for (diameter, mean), values in limits.items():
        ranges = np.arange(min(values), max(values) + 0.5, 1.0)
        for zone in ZONES:
            life = []
            for stress_range in ranges:
                a, x = net.crack_path(diameter, stress_range, mean, zone, n=200)
                life.append(mech.cycles(a, 10 ** net.predict(params, x, norm)[:, 0]))
            slope = -np.diff(np.log10(life)) / np.diff(np.log10(ranges))
            steps += slope.size
            failed += int((slope <= 0).sum())
            smallest = min(smallest, float(slope.min()))
    lowest, highest = min(min(v) for v in limits.values()), max(max(v) for v in limits.values())
    result[name] = {"combinations": len(limits) * len(ZONES), "steps": steps, "steps_without_decrease": failed,
                    "smallest_slope": smallest, "stress_range_MPa": [float(lowest), float(highest)]}
    print(name, result[name])
with open(os.path.join(RESULTS, "monotonic_life.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=1)
