"""Growth law, driving force and propagation life (Section 3.4 of the paper).

    da/dN = (C / f_GB) [g_R(R_eff) dK]^m

Units: MPa, mm and cycles; dK in MPa sqrt(m) and da/dN in m/cycle.
Mean loads are given as a fraction of the minimum breaking load (MBL).
"""
import json
import math
import os

import numpy as np

from . import sif
from .weld_zones import E, RHO, resistance_factor

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# growth law of Aursand et al. (2024): R4 base metal, free corrosion, R = 0.5
C, M = 5.74e-10, 2.0
RATIO_EXPONENT = 0.84     # g_R for negative effective stress ratio, Hellum et al. (2023)
RATIO_FLOOR = -5.0        # lower limit of R_eff, numerical assumption
E_PLANE_STRAIN = E / (1 - 0.3 ** 2) * 1e-3   # GPa, gives dG in kJ/m2

A0, ASPECT, END_DEPTH = 1.0, 0.8, 0.5        # initial depth (mm), a/c, final depth a_f/D

with open(os.path.join(DATA, "model_inputs.json"), encoding="utf-8") as _f:
    INPUTS = json.load(_f)
DEPTH = np.array(INPUTS["depth_ratio"])                       # y/D from the inner face
STRESS_RANGE = np.array(INPUTS["stress_range"])               # elastic stress range / nominal range
RESIDUAL = {float(d): np.array(v) for d, v in INPUTS["residual_stress"].items()}   # MPa
RESIDUAL_STANDARD_SHAPE = {float(d): np.array(v) for d, v in INPUTS["residual_stress_standard_shape"].items()}
ZONE_FIELDS = INPUTS["zone_fields"]                           # amplitudes per MPa of stress range

# exp(-y/(0.10 D)) term that matches the mean of the neutron data at 3.5 mm in the 114 mm link. The measured mean is
# -422.3 MPa and the unloaded link model gives -233.8 MPa
ANCHOR = -188.5 * math.exp(0.0307 / 0.10) * np.exp(-DEPTH / 0.10)


def breaking_load(diameter):
    """MBL of R4 studless chain in kN."""
    return 0.0274 * diameter ** 2 * (44.0 - 0.08 * diameter)


def breaking_stress(diameter):
    """Nominal stress at the MBL: load over the area of both legs, MPa."""
    return breaking_load(diameter) * 1e3 / (2 * math.pi * diameter * diameter / 4)


def residual_stress(diameter, case="link"):
    """Residual stress over the depth, interpolated linearly between the diameters analysed.

    case: 'link' (link model), 'none', 'anchored' (neutron-data-anchored sensitivity) or 'standard_shape' (link model
    that is proof loaded from the standard shape).
    """
    if case == "none":
        return 0 * DEPTH
    fields = RESIDUAL_STANDARD_SHAPE if case == "standard_shape" else RESIDUAL
    sizes = sorted(fields)
    upper = next((i for i in range(1, len(sizes)) if diameter <= sizes[i]), len(sizes) - 1)
    low, high = sizes[upper - 1], sizes[upper]
    w = (diameter - low) / (high - low)
    field = fields[low] * (1 - w) + fields[high] * w
    return field + ANCHOR if case == "anchored" else field


_cache = {}


def stress_intensity_path(diameter, a, case="link", aspect=ASPECT):
    """K per unit nominal stress range, and K from the residual stress, at the depths a."""
    key = (diameter, len(a), float(a[0]), float(a[-1]), case, aspect)
    if key not in _cache:
        load, res = sif.fit_stress(DEPTH, STRESS_RANGE), sif.fit_stress(DEPTH, residual_stress(diameter, case))
        _cache[key] = tuple(np.array([sif.stress_intensity(x, diameter, aspect, s) for x in a]) for s in (load, res))
    return _cache[key]


def driving_force(stress_range, mean_stress, k_unit, k_residual):
    """dK and effective stress ratio, limited to RATIO_FLOOR."""
    dk = stress_range * k_unit
    k_max = (mean_stress + stress_range / 2) * k_unit + k_residual
    ratio = np.where(k_max <= 0, RATIO_FLOOR, (k_max - dk) / np.where(k_max <= 0, 1, k_max))
    return dk, np.maximum(ratio, RATIO_FLOOR)


def ratio_factor(ratio):
    return np.where(ratio < 0, (1 - np.minimum(ratio, 0)) ** -RATIO_EXPONENT, 1.0)


def growth_rate(dk, ratio, zone, k_gb):
    return C / resistance_factor(zone, k_gb) * (ratio_factor(ratio) * dk) ** M


AIR_C, AIR_M, AIR_LIMIT = 7.79e-12, 3.0, 13.0       # Aursand et al. (2024), in air at R = 0.5; end of the measured range


def growth_rate_air_below_13(dk, ratio, zone, k_gb):
    """Second case for low dK: the lower of the two rates below 13 MPa sqrt(m)."""
    rate = growth_rate(dk, ratio, zone, k_gb)
    air = AIR_C / resistance_factor(zone, k_gb) * (ratio_factor(ratio) * dk) ** AIR_M
    return np.where(dk < AIR_LIMIT, np.minimum(rate, air), rate)


def crack_depths(diameter, n=600, a0=A0, end=END_DEPTH):
    return np.geomspace(a0, end * diameter, n)


def cycles(a, rate):
    """Integral of da / (da/dN) with the trapezoidal rule."""
    return float(np.sum(np.diff(a * 1e-3) * 0.5 * (1 / rate[1:] + 1 / rate[:-1])))


def propagation_life(diameter, stress_range, mean, zone, k_gb, case="link", n=600, law=growth_rate):
    """Cycles from a0 to a_f by direct integration of the growth law."""
    a = crack_depths(diameter, n)
    dk, ratio = driving_force(stress_range, mean * breaking_stress(diameter), *stress_intensity_path(diameter, a, case))
    return cycles(a, law(dk, ratio, zone, k_gb))



def life_to_k_max(diameter, stress_range, mean, limit, zone="WM", k_gb=0.0, n=600):
    """Cycles until K_max (applied and residual) reaches limit in MPa sqrt(m), at the latest until a_f. Sensitivity only."""
    a = crack_depths(diameter, n)
    k_unit, k_residual = stress_intensity_path(diameter, a)
    mean_stress = mean * breaking_stress(diameter)
    dk, ratio = driving_force(stress_range, mean_stress, k_unit, k_residual)
    reached = (mean_stress + stress_range / 2) * k_unit + k_residual >= limit
    last = int(reached.argmax()) + 1 if reached.any() else n
    return cycles(a[:last], growth_rate(dk, ratio, zone, k_gb)[:last])


# load cases of the training
STRESS_RANGES = list(range(40, 161, 10))
DIAMETERS = [76.0, 110.0, 140.0, 171.0]
MEAN_LOADS = [0.075, 0.10, 0.12, 0.14, 0.17, 0.20]


def load_cases():
    """All combinations (diameter, stress range, mean load) with a positive minimum load."""
    return [(d, s, m) for d in DIAMETERS for s in STRESS_RANGES for m in MEAN_LOADS
            if m * breaking_stress(d) - s / 2 > 0]


def network_inputs(zone, stress_range, mean_stress, a, diameter, dk, ratio):
    """Seven branch inputs (zone and load) and three trunk inputs (crack state) for every depth."""
    field = ZONE_FIELDS[zone]
    x = np.empty((len(a), 10))
    x[:, :7] = [field["eps_eq"] * stress_range, field["sig_loc"] * stress_range / E, field["S22"] * stress_range / E,
                field["LE22"] * stress_range, RHO[zone],
                (mean_stress - stress_range / 2) / (mean_stress + stress_range / 2), stress_range / E]
    x[:, 7] = a / (END_DEPTH * diameter)
    x[:, 8] = np.log10(dk)
    x[:, 9] = ratio
    return x
