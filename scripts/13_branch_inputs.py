"""Influence of the plastic material data on the crack-growth life, which is possible only through the branch inputs.

1. Spread of the amplitudes per MPa of stress range over the eight levels of the weld model. The first loading is elastic
   at the lowest levels and plastic at the notch at the highest, so the spread shows the effect of the plastic strain.
2. Life from both networks when the four stress and strain inputs are changed by this spread, with all combinations of signs.
3. Share of the life with an effective stress ratio between 0 and 0.2.
Output: results/branch_inputs.json.
"""
import itertools
import json
import os

import numpy as np

from _paths import DATA, RESULTS
from nofm import mechanics as mech
from nofm import network as net
from nofm.weld_zones import ZONES

FIELDS = ("strain_amplitude_equivalent", "stress_amplitude_mises", "stress_amplitude_axial", "strain_amplitude_axial")
ratios = {(zone, name): [] for zone in ZONES for name in FIELDS}
for maximum in range(140, 281, 20):
    with open(os.path.join(DATA, "weld_model", "weld_%d_base.json" % maximum), encoding="utf-8") as f:
        level = json.load(f)
    for zone, name in ratios:
        ratios[zone, name].append(level[zone][name] / (maximum / 2))
spread = max((max(v) - min(v)) / np.mean(v) for v in ratios.values())
print("largest spread over the levels: %.2f %%" % (100 * spread))

with open(os.path.join(RESULTS, "propagation_study.json"), encoding="utf-8") as f:
    cases = [(c["diameter_mm"], c["stress_range_MPa"], c["mean_load"]) for c in json.load(f)]


def largest_change(name, size):
    params, norm = net.load(os.path.join(RESULTS, "networks", name + ".npz"))
    largest = 0.0
    for case in cases:
        for zone in ZONES:
            a, x = net.crack_path(*case, zone)
            life = mech.cycles(a, 10 ** net.predict(params, x, norm)[:, 0])
            for signs in itertools.product((-1, 1), repeat=4):
                changed = x.copy()
                changed[:, :4] *= 1 + size * np.array(signs)
                largest = max(largest, abs(mech.cycles(a, 10 ** net.predict(params, changed, norm)[:, 0]) / life - 1))
    return largest


changes = {}
for name in ("null", "gbld"):
    for size in (0.006, 0.05):
        changes["%s_%g" % (name, size)] = largest_change(name, size)
        print("network %-5s inputs changed by %.1f %%: life changes by at most %.2f %%" % (name, 100 * size, 100 * changes["%s_%g" % (name, size)]))

shares = []
for diameter, stress_range, mean in cases:
    a = mech.crack_depths(diameter)
    dk, ratio = mech.driving_force(stress_range, mean * mech.breaking_stress(diameter), *mech.stress_intensity_path(diameter, a))
    rate = mech.growth_rate(dk, ratio, "PM", 0.0)
    steps = np.diff(a) * 0.5 * (1 / rate[1:] + 1 / rate[:-1])
    middle = (ratio[1:] + ratio[:-1]) / 2
    shares.append(float(steps[(middle >= 0) & (middle < 0.2)].sum() / steps.sum()))
print("share of the life with 0 <= R_eff < 0.2: %.2f to %.2f" % (min(shares), max(shares)))
with open(os.path.join(RESULTS, "branch_inputs.json"), "w", encoding="utf-8") as f:
    json.dump({"spread_over_levels": float(spread), "largest_life_change": changes, "share_ratio_0_to_0.2": shares}, f, indent=1)
