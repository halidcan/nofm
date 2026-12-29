"""Mode I stress intensity factors for a semi-elliptical surface crack in a round bar.

Solution of Aursand and Skallerud, Theoretical and Applied Fracture Mechanics 112 (2021) 102904, with the
coefficients published by Aursand (2020), Mendeley Data, doi:10.17632/xx3zzj8xb2.1, licence CC BY 4.0.

    K_I = sum F_i(alpha, beta, gamma, xi) * sigma_i * sqrt(pi * a),   i = 0..6

alpha  a/c, aspect ratio of the crack
beta   a/D, calibrated for 0.03 <= beta <= 0.5
gamma  curvature of the bar, 0 for a straight bar
xi     position on the crack front, 0 at the deepest point

The stress on the uncracked plane is
    s(x, y) = s0 + s1 (1 - 2y/D) + s2 (1 - 4y^2/D^2) + s3 (1 - 8y^3/D^3)
              + s4 (1 - 4x^2/D^2) + s5 (1 - 8|x|^3/D^3) + s6 (1 - 8x^2 y/D^3)
with y the depth from the crack origin and x the distance across the bar.

For beta < 0.03 the factors are interpolated linearly between the plate solution of Newman and Raju,
Engineering Fracture Mechanics 15 (1981) 185-192, at beta = 0 and the bar solution at beta = 0.03.
"""
import math
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sif_coefficients")
BETA_MIN = 0.03


def _read(name):
    with open(os.path.join(DATA, name), encoding="utf-8-sig") as f:
        f.readline()
        return np.array([[float(v) for v in line.split(",")] for line in f if line.strip()])


_full = _read("polynomial_coefficients_full.txt")
_centre = _read("polynomial_coefficients_center.txt")
_edge = _read("polynomial_coefficients_edge.txt")
FULL = _full[:, 1:5].astype(int), _full[:, 5:12]
CENTRE = _centre[:, 1:4].astype(int), _centre[:, 4:11]
EDGE = _edge[:, 1:4].astype(int), _edge[:, 4:11]


def _power(value, exponents):
    return np.where(exponents == 0, 1.0, np.power(value, exponents))


def _bar_factors(alpha, beta, gamma, xi):
    if xi == 0.0:
        exponents, coefficients = CENTRE
    elif abs(xi - 0.9) < 1e-12:
        exponents, coefficients = EDGE
    else:
        exponents, coefficients = FULL
    terms = _power(alpha, exponents[:, 0]) * _power(beta, exponents[:, 1]) * _power(gamma, exponents[:, 2])
    if exponents.shape[1] == 4:
        terms = terms * _power(xi, exponents[:, 3])
    return terms @ coefficients


def plate_factor(alpha, xi):
    """Newman-Raju factor for a surface crack in a plate much thicker than the crack, 0 < a/c <= 1."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("the plate solution is implemented for 0 < a/c <= 1")
    phi = math.acos(min(max(xi, 0.0), 1.0))
    q = 1.0 + 1.464 * alpha ** 1.65
    m1 = 1.13 - 0.09 * alpha
    g = 1.0 + 0.1 * (1.0 - math.sin(phi)) ** 2
    f = (alpha ** 2 * math.cos(phi) ** 2 + math.sin(phi) ** 2) ** 0.25
    return m1 * g * f / math.sqrt(q)


def geometry_factors(alpha, beta, gamma=0.0, xi=0.0):
    """F_0 to F_6."""
    if beta >= BETA_MIN:
        return _bar_factors(alpha, beta, gamma, xi)
    plate = np.full(7, plate_factor(alpha, xi))
    return plate + (_bar_factors(alpha, BETA_MIN, gamma, xi) - plate) * (beta / BETA_MIN)


def stress_intensity(a, diameter, alpha, sigma, gamma=0.0, xi=0.0):
    """K_I in MPa sqrt(m); a and diameter in mm, sigma are the seven stress coefficients in MPa."""
    factors = geometry_factors(alpha, a / diameter, gamma, xi)
    return float(np.dot(factors, np.asarray(sigma, float)) * math.sqrt(math.pi * a * 1e-3))


def fit_stress(depth_ratio, stress):
    """Coefficients s0 to s3 fitted by least squares on the centre line x = 0; s4 to s6 are zero."""
    y = np.asarray(depth_ratio, float)
    basis = np.column_stack([np.ones_like(y), 1 - 2 * y, 1 - 4 * y ** 2, 1 - 8 * y ** 3])
    solution, *_ = np.linalg.lstsq(basis, np.asarray(stress, float), rcond=None)
    return np.concatenate([solution, np.zeros(3)])
