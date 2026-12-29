"""Lives in the ten zones, comparison with the 29 full-scale tests, and coverage of the Monte Carlo dropout band.

The tests are read here only. They are not used in the training, and no parameter is adjusted to them.
Output: results/evaluation.json and results/test_lives.csv.
"""
import csv
import json
import os

import numpy as np

from _paths import NETWORKS, RESULTS
from nofm import mechanics, network
from nofm.tests_data import error_statistics, life_at_test, read_tests
from nofm.weld_zones import ZONES

nets = {name: network.load(os.path.join(NETWORKS, name + ".npz")) for name in ("null", "gbld", "gbld_no_physics")}


def direct(k_gb, case):
    return lambda d, s, m: mechanics.propagation_life(d, s, m, "WM", k_gb, case)


def surrogate(name):
    return lambda d, s, m: network.network_life(*nets[name], d, s, m, "WM")


MODELS = {
    "link_null": direct(0.0, "link"), "link_null_nofm": surrogate("null"),
    "link_gbld": direct(0.5, "link"), "link_gbld_nofm": surrogate("gbld"),
    "link_gbld_nofm_no_physics": surrogate("gbld_no_physics"),
    "none_null": direct(0.0, "none"), "none_gbld": direct(0.5, "none"),
    "anchored_null": direct(0.0, "anchored"), "anchored_gbld": direct(0.5, "anchored"),
    "standard_shape_null": direct(0.0, "standard_shape"),
    "air_below_13_null": lambda d, s, m: mechanics.propagation_life(d, s, m, "WM", 0.0,
                                                                    law=mechanics.growth_rate_air_below_13),
}
result = {}

# zones, 76 mm link, 99 MPa, mean load 20 % of the MBL
result["zones"] = {zone: {
    "null": mechanics.propagation_life(76.0, 99, 0.20, zone, 0.0),
    "gbld": mechanics.propagation_life(76.0, 99, 0.20, zone, 0.5),
    "nofm": network.network_life(*nets["gbld"], 76.0, 99, 0.20, zone)} for zone in ZONES}

# tests
tests = read_tests()
cycles = [t["cycles"] for t in tests]
lives = {name: [life_at_test(t, model) for t in tests] for name, model in MODELS.items()}
result["tests"] = {name: error_statistics([v[0] for v in values], cycles) for name, values in lives.items()}
result["tests_by_batch"] = {}
for batch in dict.fromkeys(t["batch"] for t in tests):
    rows = [i for i, t in enumerate(tests) if t["batch"] == batch]
    result["tests_by_batch"][batch] = {name: error_statistics([values[i][0] for i in rows], [cycles[i] for i in rows])
                                       for name, values in lives.items()}

# the possible end values of the VIC-R4 conditions instead of the geometric mean
result["tests_end_values"] = {name: {"shortest": error_statistics([v[1] for v in lives[name]], cycles),
                                     "longest": error_statistics([v[2] for v in lives[name]], cycles)}
                              for name in ("link_null", "anchored_null")}

# scatter of the tests about their own S-N line
x, y = np.log10([t["stress_range"] for t in tests]), np.log10(cycles)
result["sn_line_sd"] = float((y - np.polyval(np.polyfit(x, y, 1), x)).std(ddof=1))


# integration stopped when K_max reaches an assumed limit
result["end_at_k_max"] = {str(limit): error_statistics(
    [life_at_test(t, lambda d, s, m: mechanics.life_to_k_max(d, s, m, limit))[0] for t in tests], cycles)
    for limit in (100, 150, 200)}


def crack_state(case, condition):
    """Whether the crack is closed during the whole cycle, and whether the lower limit of R_eff is reached."""
    diameter, stress_range, mean = condition
    k_unit, k_residual = mechanics.stress_intensity_path(diameter, mechanics.crack_depths(diameter), case)
    k_max = (mean * mechanics.breaking_stress(diameter) + stress_range / 2) * k_unit + k_residual
    closed = k_max <= 0
    ratio = np.where(closed, -np.inf, 1 - stress_range * k_unit / np.where(closed, 1, k_max))
    return bool(closed.any()), bool((ratio < mechanics.RATIO_FLOOR).any())


reference_floor = mechanics.RATIO_FLOOR
states = {case: [[crack_state(case, c) for c in t["conditions"]] for t in tests] for case in ("link", "anchored")}
result["closed_cracks"] = {case: {"tests_closed": sum(any(s[0] for s in t) for t in values),
                                  "tests_at_limit": sum(any(s[1] for s in t) for t in values)}
                           for case, values in states.items()}
result["ratio_limit"] = {}
for limit in (-2.0, -5.0, -10.0):
    mechanics.RATIO_FLOOR = limit
    result["ratio_limit"]["%g" % limit] = {
        case: error_statistics([life_at_test(t, direct(0.0, case))[0] for t in tests], cycles)
        for case in ("link", "anchored")}
mechanics.RATIO_FLOOR = reference_floor

# coverage of the labels and of the tests by the Monte Carlo dropout band
LEVELS = (50, 68, 95)
params, norm = nets["gbld"]
inputs, labels = network.make_labels(0.5, mechanics.load_cases(), seed=11)
rows = np.random.default_rng(0).integers(0, len(inputs), 10000)
rng = np.random.default_rng(5)
draws = np.array([network.predict(params, inputs[rows], norm, network.dropout_masks(rng, 1, 0.1))[:, 0]
                  for _ in range(100)])
samples = {name: [np.concatenate([network.sampled_lives(*nets[name], *c, "WM") for c in t["conditions"]]) for t in tests]
           for name in ("gbld", "null")}


def inside(value, sample, level, axis=None):
    return (value >= np.percentile(sample, 50 - level / 2, axis)) & (value <= np.percentile(sample, 50 + level / 2, axis))


result["coverage"] = {str(level): {"labels": float(np.mean(inside(labels[rows, 0], draws, level, 0))),
                                   **{"tests_" + name: [t["number"] for t, n, s in zip(tests, cycles, samples[name])
                                                        if inside(n, s, level)] for name in samples}}
                      for level in LEVELS}

with open(os.path.join(RESULTS, "evaluation.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=1)
with open(os.path.join(RESULTS, "test_lives.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["number", "batch", "stress_range_MPa", "cycles_to_failure"]
                    + [name + suffix for name in MODELS for suffix in ("", "_shortest", "_longest")]
                    + ["closed_link", "closed_anchored"])
    for i, t in enumerate(tests):
        writer.writerow([t["number"], t["batch"], t["stress_range"], t["cycles"]]
                        + ["%.6g" % v for name in MODELS for v in lives[name][i]]
                        + [int(any(s[0] for s in states[case][i])) for case in ("link", "anchored")])
for name, s in result["tests"].items():
    print("%-28s bias %+.2f  RMSE %.2f  SD %.2f" % (name, s["bias"], s["rmse"], s["sd"]))
