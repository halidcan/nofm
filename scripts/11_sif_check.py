"""Verification of nofm/sif.py (Table S4).

1. Geometry factors of a straight bar against the finite-element values published with the solution of Aursand and
   Skallerud (Aursand 2020, Mendeley Data, doi:10.17632/xx3zzj8xb2.1, file FEA_results.txt), for xi <= 0.82.
2. Deepest point at a/D = 0.03 against the plate solution of Newman and Raju.
3. Example of Aursand and Skallerud (2021), Section 3.3: crack at the crown of a 114 mm link with a/c = 1, a/D = 0.1 and
   D/R_c = 0.85. The full model is compared with a straight bar and a linear stress distribution.

Output: results/sif_check.json.
"""
import json
import os

import numpy as np

from _paths import DATA, RESULTS
from nofm.sif import FULL, _bar_factors, plate_factor, stress_intensity

with open(os.path.join(DATA, "sif_coefficients", "FEA_results.txt"), encoding="utf-8-sig") as f:
    f.readline()
    fea = np.array([[float(v) for v in line.split(",")] for line in f if line.strip()])     # gamma, beta, alpha, xi, F0 to F6
straight = fea[(fea[:, 0] == 0) & (fea[:, 3] <= 0.82 + 1e-9)]


def full_factors(alpha, beta, gamma, xi):
    """The coefficients for the whole crack front, also at xi = 0."""
    exponents, coefficients = FULL
    values = np.array([alpha, beta, gamma, xi])
    return np.prod(np.where(exponents == 0, 1.0, values ** exponents), axis=1) @ coefficients


def compare(rows, function):
    calculated = np.array([function(r[2], r[1], r[0], r[3]) for r in rows])
    published = rows[:, 4:11]
    error = abs(calculated / published - 1)
    r2 = 1 - ((calculated - published) ** 2).sum(0) / ((published - published.mean(0)) ** 2).sum(0)
    return {"values": int(error.size), "max_error_percent": 100 * float(error.max()), "lowest_R2": float(r2.min())}


deepest = straight[straight[:, 3] == 0]
used = deepest[abs(deepest[:, 2] - 0.8) < 1e-9]
result = {"whole_front": compare(straight, full_factors), "deepest_point": compare(deepest, _bar_factors),
          "deepest_point_a_c_0.8": compare(used, _bar_factors),
          "depths_a_c_0.8": sorted(set(used[:, 1].tolist())),
          "plate": {"%g" % a: 100 * float(_bar_factors(a, 0.03, 0.0, 0.0)[0] / plate_factor(a, 0.0) - 1)
                    for a in (0.4, 0.6, 0.8, 1.0)}}

SEVEN = ([655.0, -120.0, 54.1, -193.6, 69.3, -113.2, -256.1], [570.9, -273.9, 63.5, -218.9, 102.2, -97.7, -273.0])
LINEAR = ([386.2, -350.5, 0, 0, 0, 0, 0], [316.7, -511.3, 0, 0, 0, 0, 0])
for xi in (0.0, 0.9):
    model = [stress_intensity(11.4, 114.0, 1.0, s, 0.85, xi) for s in SEVEN]
    simple = [stress_intensity(11.4, 114.0, 1.0, s, 0.0, xi) for s in LINEAR]
    result["example_xi_%g" % xi] = {
        "K_max_model": model[0], "K_max_simplified": simple[0],
        "difference_K_max_percent": 100 * (model[0] / simple[0] - 1),
        "difference_dK_percent": 100 * abs((model[0] - model[1]) / (simple[0] - simple[1]) - 1)}
with open(os.path.join(RESULTS, "sif_check.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=1)
print(json.dumps(result, indent=1))
