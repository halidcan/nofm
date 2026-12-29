"""Three additional checks that are quoted in Sections 3.3 and 3.4 and in the supplementary material.

1. Stress variation across the bar. All seven coefficients of the stress polynomial are fitted to the stress on the
   half of the weld plane next to the inner face, instead of four coefficients on the centre line.
2. Tests with an uncertain steel grade. The five first failures of the ND batch at 80 MPa, which are of grade R3 or R4,
   are treated as R4 and added to the 29 tests.
3. Smith-Watson-Topper parameter on the critical plane instead of the plane normal to the bar axis, at 140 MPa.

Needs raw_fields. Output: results/section_check.json.
"""
import csv
import json
import os

import numpy as np
from scipy.spatial import cKDTree

from _paths import DATA, RESULTS, ROOT
from nofm import mechanics as mech
from nofm.link_mesh import BEFORE_PROOF, MESHES, STANDARD, link_nodes
from nofm.sif import stress_intensity
from nofm.tests_data import error_statistics, life_at_test, read_tests
from nofm.weld_zones import ZONES, initiation_life

RUNS = {76.0: ("D76_coarse_damped", "coarse"), 114.0: ("D114", "base"), 142.0: ("D142_coarse", "coarse"),
        171.0: ("D171", "base")}


def weld_plane(run, diameter, shape, mesh_name, steps):
    """Depth y/D, distance across the bar x/D and the longitudinal stress of every step at the nodes of the weld plane."""
    x, path, section, *_ = link_nodes(diameter, shape, MESHES[mesh_name])
    n_section = x.shape[1]
    field = np.load(os.path.join(ROOT, "raw_fields", "link_%s_fields.npz" % run))
    a, b, c = path[0]["tangent"]
    stress = []
    for step in steps:
        s = field["S_" + step][1:n_section + 1]
        stress.append(s[:, 0] * a * a + s[:, 1] * b * b + s[:, 2] * c * c
                      + 2 * (s[:, 3] * a * b + s[:, 4] * a * c + s[:, 5] * b * c))
    return (1 + section[:, 0]) / 2, section[:, 1] / 2, stress


def fit_section(y, x, stress):
    weight = cKDTree(np.column_stack([y, x])).query(np.column_stack([y, x]), k=7)[0][:, -1]    # node spacing
    use = y <= 0.5 + 1e-9
    basis = np.column_stack([np.ones_like(y), 1 - 2 * y, 1 - 4 * y ** 2, 1 - 8 * y ** 3,
                             1 - 4 * x ** 2, 1 - 8 * abs(x) ** 3, 1 - 8 * x ** 2 * y])
    return np.linalg.lstsq((basis * weight[:, None])[use], (stress * weight)[use], rcond=None)[0]


y, x, (low, high) = weld_plane("D145_elastic", 145.0, STANDARD, "base", ("EL10", "EL25"))
LOAD = fit_section(y, x, (high - low) / (0.15 * mech.breaking_stress(145.0)))
RESIDUAL = {}
for d, (run, mesh_name) in RUNS.items():
    y, x, (stress,) = weld_plane(run, d, BEFORE_PROOF[d], mesh_name, ("UNLOAD",))
    RESIDUAL[d] = fit_section(y, x, stress) - 0.02 * mech.breaking_stress(d) * LOAD


def section_life(d, stress_range, mean):
    sizes = sorted(RESIDUAL)
    i = next(i for i in range(1, len(sizes)) if d <= sizes[i])
    w = (d - sizes[i - 1]) / (sizes[i] - sizes[i - 1])
    residual = RESIDUAL[sizes[i - 1]] * (1 - w) + RESIDUAL[sizes[i]] * w
    a = mech.crack_depths(d)
    k = [np.array([stress_intensity(v, d, mech.ASPECT, s) for v in a]) for s in (LOAD, residual)]
    dk, ratio = mech.driving_force(stress_range, mean * mech.breaking_stress(d), *k)
    return mech.cycles(a, mech.growth_rate(dk, ratio, "WM", 0.0))


def centre_life(d, stress_range, mean):
    return mech.propagation_life(d, stress_range, mean, "WM", 0.0)


def ratios(cases):
    values = [section_life(*c) / centre_life(*c) for c in cases]
    return [min(values), max(values)]


tests = read_tests()
cycles = [t["cycles"] for t in tests]
reference = [(d, s, m) for d in (76.0, 171.0) for m in (0.10, 0.14, 0.20) for s in (66, 99, 132)
             if m * mech.breaking_stress(d) - s / 2 > 0]
with open(os.path.join(DATA, "nd_batch_records.csv"), encoding="utf-8") as f:
    uncertain = [r for r in csv.DictReader(f) if r["grade"] == "R3 or R4" and r["in_Lone_2023"] == "yes"]
result = {
    "life_ratio_reference_cases": ratios(reference),
    "life_ratio_test_conditions": ratios([c for t in tests for c in t["conditions"]]),
    "tests_all_coefficients": error_statistics([life_at_test(t, section_life)[0] for t in tests], cycles),
    "tests_with_uncertain_grade": error_statistics(
        [life_at_test(t, centre_life)[0] for t in tests]
        + [centre_life(76.0, float(r["stress_range_MPa"]), 0.20) for r in uncertain],
        cycles + [float(r["cycles"]) for r in uncertain]),
}

# critical plane: the normal is rotated in the plane of the weld model, and the product of the maximum normal stress and the
# normal strain amplitude is maximised at the integration point with the largest strain amplitude of the zone
with open(os.path.join(DATA, "weld_model", "weld_280_base.json"), encoding="utf-8") as f:
    zones = json.load(f)
field = np.load(os.path.join(ROOT, "raw_fields", "weld_280_base_fields.npz"))
point = {k: i for i, k in enumerate(zip(field["point_element"], field["point_number"]))}
angle = np.radians(np.arange(0, 180, 0.5))
cos, sin = np.cos(angle), np.sin(angle)
result["critical_plane"] = {}
for zone in ZONES:
    i = point[zones[zone]["element"], zones[zone]["point"]]
    up, down = (field["S_CYCLE15_" + s][i].astype(float) for s in ("UP", "DOWN"))
    strain = (field["LE_CYCLE15_UP"][i].astype(float) - field["LE_CYCLE15_DOWN"][i]) / 2
    normal = [s[0] * cos ** 2 + s[1] * sin ** 2 + 2 * s[3] * sin * cos for s in (up, down)]
    product = np.maximum(*normal) * abs(strain[0] * cos ** 2 + strain[1] * sin ** 2 + strain[3] * sin * cos)
    axial = zones[zone]["stress_maximum_axial"] * zones[zone]["strain_amplitude_axial"]
    result["critical_plane"][zone] = {"angle_to_bar_axis_deg": abs(float(np.degrees(angle[product.argmax()])) - 90),
                                      "life_critical_plane": initiation_life(float(product.max()), zone, 1.0),
                                      "life_axial_plane": initiation_life(axial, zone, 1.0)}
with open(os.path.join(RESULTS, "section_check.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=1)
print(json.dumps(result, indent=1))
