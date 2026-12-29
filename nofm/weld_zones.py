"""Weld zones of the reference weldment: microstructure, hardness and strain-life constants.

The microstructural values and the hardness are adopted reference values (Tables 2 and 5 of the paper).
"""
import math

ZONES = ["WM", "HAZ1", "HAZ2", "HAZ3", "HAZ4", "TZ1", "TZ2", "TZ3", "TZ4", "PM"]

# grain size (um), aspect ratio, high-angle boundary fraction, high-angle misorientation (deg), hardness (HV)
DESCRIPTORS = {
    "WM":   (20.0, 2.50, 0.42, 35.0, 303),
    "HAZ1": (60.0, 4.00, 0.33, 40.0, 420),
    "HAZ2": (35.0, 2.80, 0.40, 38.0, 385),
    "HAZ3": (22.0, 1.80, 0.50, 36.0, 350),
    "HAZ4": (15.0, 1.40, 0.55, 35.0, 320),
    "TZ1":  (13.0, 1.30, 0.57, 35.0, 315),
    "TZ2":  (12.0, 1.20, 0.58, 35.0, 312),
    "TZ3":  (11.0, 1.15, 0.59, 35.0, 308),
    "TZ4":  (10.5, 1.10, 0.60, 35.0, 305),
    "PM":   (10.0, 1.00, 0.62, 35.0, 303),
}
THETA_LOW = 8.0          # misorientation of low-angle boundaries (deg)
THETA_CRITICAL = 15.0    # limit between low- and high-angle boundaries (deg)
ALPHA, BETA = 0.50, 0.30  # weights of the two boundary types

E = 207000.0             # MPa
YIELD_PM = 843.0         # true yield stress of the parent metal, MPa


def shape_factor(aspect_ratio):
    """Boundary area of a prolate grain relative to a sphere of the same volume."""
    if aspect_ratio <= 1.001:
        return 1.0
    e = math.sqrt(1.0 - 1.0 / aspect_ratio ** 2)
    prolate = 3.0 / (2.0 * aspect_ratio) * (1.0 + aspect_ratio * math.asin(e) / e)
    return prolate / (3.0 / aspect_ratio ** (1.0 / 3.0))


def boundary_density(zone):
    """Grain-boundary length density rho_GB in 1/mm: boundary area per unit volume, weighted by misorientation.

    6/d * shape factor is the surface of one grain per unit volume. Every boundary is shared by two grains.
    """
    size, aspect, high, theta_high, _ = DESCRIPTORS[zone]
    w_low = ALPHA * (THETA_LOW / THETA_CRITICAL) ** 2
    w_high = 1.0 + BETA * math.log(theta_high / THETA_CRITICAL)
    return 6.0 / (size * 1e-3) * shape_factor(aspect) / 2 * ((1.0 - high) * w_low + high * w_high)


RHO = {zone: round(boundary_density(zone), 2) for zone in ZONES}
RHO_MEAN = round(sum(RHO.values()) / len(RHO), 2)


def resistance_factor(zone, k_gb):
    """f_GB relative to the parent metal. k_gb = 0 is the model without GBLD."""
    return math.exp(k_gb * (RHO[zone] - RHO["PM"]) / RHO_MEAN)


def strain_life_constants(zone):
    """Yield stress, sigma_f' (MPa) and epsilon_f' from the hardness."""
    hv = DESCRIPTORS[zone][4]
    hb = 0.9801 * hv ** 0.9941
    yield_stress = YIELD_PM * hv / DESCRIPTORS["PM"][4]
    return yield_stress, 4.25 * hb + 225.0, (0.32 * hb ** 2 - 487.0 * hb + 191000.0) / E


def initiation_life(strain_amplitude, zone=None, max_stress=None, constants=None):
    """Cycles to initiation by bisection.

    Coffin-Manson if max_stress is None, otherwise Smith-Watson-Topper.
    constants: (sigma_f', epsilon_f', b, c); the hardness-based values are used if it is not given.
    """
    if constants is None:
        _, sf, ef = strain_life_constants(zone)
        constants = (sf, ef, -0.09, -0.56)
    sf, ef, b, c = constants

    def damage(n):
        if max_stress is None:
            return sf / E * (2 * n) ** b + ef * (2 * n) ** c
        return sf ** 2 / E * (2 * n) ** (2 * b) + sf * ef * (2 * n) ** (b + c)

    load = strain_amplitude if max_stress is None else strain_amplitude * max_stress
    low, high = 1.0, 1e15
    for _ in range(200):
        mid = math.sqrt(low * high)
        low, high = (mid, high) if damage(mid) > load else (low, mid)
    return low
