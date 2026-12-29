"""Reference lives and sensitivity of the propagation life, 76 and 171 mm links (Tables 12 to 14).

The growth law without GBLD is integrated directly. Output: results/propagation_study.json.
"""
import json
import os

import numpy as np

from _paths import RESULTS
from nofm import mechanics as mech
from nofm.sif import fit_stress, stress_intensity

POSITIVE_EXPONENT = 0.0946                              # Huang and Moan (2007), positive stress ratios
HELLUM_C, HELLUM_M = 4.119e-12, 3.45                    # growth law of Hellum et al. (2023)
AURSAND_C_02, AURSAND_M_02 = 1.90e-9, 1.6               # Aursand et al. (2024), R = 0.2
UPPER_LIMIT = 36.0                                      # upper end of the measured range (MPa sqrt(m))
AIR_C, AIR_M, AIR_LIMIT = 7.79e-12, 3.0, 13.0           # rate in air, used below 13 MPa sqrt(m)


def huang_moan(ratio):
    """Factor for positive ratios, equal to 1 at R = 0."""
    low = (1 - np.minimum(ratio, 0.5)) ** -POSITIVE_EXPONENT
    high = (1.05 - 1.4 * ratio + 0.6 * ratio ** 2) ** -POSITIVE_EXPONENT
    return np.where(ratio <= 0.5, low, high)


def life(diameter, stress_range, mean, residual=None, a0=1.0, end=0.5, aspect=0.8, law="reference", correction="reference",
         details=False):
    residual = mech.residual_stress(diameter) if residual is None else residual
    a = mech.crack_depths(diameter, 600, a0, end)
    load_fit, residual_fit = fit_stress(mech.DEPTH, mech.STRESS_RANGE), fit_stress(mech.DEPTH, residual)
    k_unit = np.array([stress_intensity(x, diameter, aspect, load_fit) for x in a])
    k_residual = np.array([stress_intensity(x, diameter, aspect, residual_fit) for x in a])
    dk, ratio = mech.driving_force(stress_range, mean * mech.breaking_stress(diameter), k_unit, k_residual)

    factor = mech.ratio_factor(ratio)
    if correction == "none":
        factor = np.ones_like(dk)
    elif correction == "positive":
        factor = np.where(ratio > 0.5, huang_moan(np.minimum(ratio, 0.95)) / 0.5 ** -POSITIVE_EXPONENT, factor)

    rate = mech.C * (factor * dk) ** mech.M
    if law == "aursand_02":
        rate = AURSAND_C_02 * (factor * dk) ** AURSAND_M_02
    elif law == "hellum":
        factor = np.where(ratio < 0, factor, huang_moan(np.minimum(ratio, 0.95)))
        rate = HELLUM_C * (factor * dk) ** HELLUM_M
    elif law == "air_below_13":
        rate = np.where(dk < AIR_LIMIT, np.minimum(rate, AIR_C * (factor * dk) ** AIR_M), rate)

    if not details:
        return mech.cycles(a, rate)
    steps = np.diff(a * 1e-3) * 0.5 * (1 / rate[1:] + 1 / rate[:-1])
    middle = lambda v: (v[1:] + v[:-1]) / 2
    return {"life": float(steps.sum()), "ratio_at_a0": float(ratio[0]), "dk_at_a0": float(dk[0]),
            "effective_dk_at_a0": float((factor * dk)[0]),
            "share_effective_below_13": float(steps[middle(factor * dk) < AIR_LIMIT].sum() / steps.sum()), "dk_at_end": float(dk[-1]),
            "share_negative_ratio": float(steps[middle(ratio) < 0].sum() / steps.sum()),
            "share_below_13": float(steps[middle(dk) < AIR_LIMIT].sum() / steps.sum()),
            "share_above_36": float(steps[middle(dk) > UPPER_LIMIT].sum() / steps.sum())}


def variants(diameter):
    link = mech.residual_stress(diameter)
    return {
        "no_residual_stress": dict(residual=0 * link),
        "anchored_residual_stress": dict(residual=mech.residual_stress(diameter, "anchored")),
        "standard_start_shape": dict(residual=mech.residual_stress(diameter, "standard_shape")),
        "no_ratio_correction": dict(correction="none"),
        "huang_moan_positive": dict(correction="positive"),
        "hellum_law": dict(law="hellum"),
        "aursand_R02": dict(law="aursand_02"),
        "air_below_13": dict(law="air_below_13"),
        "a0_0.2mm": dict(a0=0.2),
        "a0_0.03D": dict(a0=0.03 * diameter),
        "aspect_0.6": dict(aspect=0.6),
        "aspect_1.0": dict(aspect=1.0),
        "end_0.4D": dict(end=0.4),
        "end_0.3D": dict(end=0.3),
    }


study = []
for d in (76.0, 171.0):
    for m in (0.10, 0.14, 0.20):
        for s in (66, 99, 132):
            if m * mech.breaking_stress(d) - s / 2 <= 0:
                continue
            case = {"diameter_mm": d, "mean_load": m, "stress_range_MPa": s, **life(d, s, m, details=True)}
            case["ratio_to_reference"] = {name: life(d, s, m, **change) / case["life"]
                                          for name, change in variants(d).items()}
            case["ratio_to_reference"].update({"end_at_K_max_%d" % k: mech.life_to_k_max(d, s, m, k) / case["life"]
                                               for k in (100, 150, 200)})
            study.append(case)
with open(os.path.join(RESULTS, "propagation_study.json"), "w", encoding="utf-8") as f:
    json.dump(study, f, indent=1)
print("%d load cases written" % len(study))
