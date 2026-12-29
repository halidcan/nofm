"""Writes the numerical tables of the paper as csv files in results/tables.

Tables 3 to 5 and 7 of the paper list inputs and references and are not repeated here. The values measured by others in
Table 8 are not included either.
"""
import csv
import json
import os

import numpy as np

from _paths import DATA, LEFT_OUT, NETWORKS, RESULTS, TABLES
from nofm import mechanics, weld_zones
from nofm.link_mesh import BEFORE_PROOF
from nofm.tests_data import read_tests
from nofm.weld_zones import ZONES


def read(*path):
    with open(os.path.join(*path), encoding="utf-8") as f:
        return json.load(f)


def table(name, header, rows):
    with open(os.path.join(TABLES, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


profiles = read(DATA, "link_model", "profiles.json")
study = read(DATA, "weld_model", "mesh_study.json")
levels = {maximum // 2: read(DATA, "weld_model", "weld_%d_base.json" % maximum) for maximum in range(140, 281, 20)}
propagation = read(RESULTS, "propagation_study.json")
evaluation = read(RESULTS, "evaluation.json")
networks = {name: read(NETWORKS, name + ".json") for name in
            ("null", "gbld", "gbld_no_physics", "gbld_griffith_only", "gbld_slope_only", "gbld_weights_0.01", "gbld_weights_1")}

rows = []
for zone in ZONES:
    size, aspect, high, _, hv = weld_zones.DESCRIPTORS[zone]
    yield_stress, sf, ef = weld_zones.strain_life_constants(zone)
    rows.append([zone, size, aspect, high, weld_zones.RHO[zone], hv, "%.0f" % yield_stress, "%.0f" % sf, "%.3f" % ef,
                 "%.2f" % (1 / weld_zones.resistance_factor(zone, 0.5))])
table("table_02_zones", ["zone", "grain_size_um", "aspect_ratio", "high_angle_fraction", "rho_GB_per_mm", "HV", "yield_MPa",
                         "sigma_f_MPa", "epsilon_f", "1/f_GB"], rows)

table("table_06_mesh_study_weld", ["zone"] + ["strain_1e-4_%d" % n for n in study["elements"].values()]
      + ["stress_MPa_%d" % n for n in study["elements"].values()],
      [[zone] + ["%.2f" % (v * 1e4) for v in z["strain"].values()] + ["%.1f" % v for v in z["stress"].values()]
       for zone, z in study["zones"].items()])

elastic = {name: profiles["D145_elastic" + suffix]
          for name, suffix in (("coarse", "_coarse"), ("base", ""), ("fine", "_fine"))}
table("table_08_stress_concentration", ["mesh", "crown", "inner_bend", "weld_plane_inner_face"],
      [[name, "%.2f" % p["crown_range"][-1], "%.2f" % p["inner_bend_maximum"], "%.2f" % p["weld_range"][0]]
       for name, p in elastic.items()])


def stress_at(run, location, depth_mm):
    """Residual stress of the unloaded link: the elastic stress at the remaining load of 2 % of the MBL is subtracted."""
    p = profiles[run]
    position = depth_mm / p["diameter_mm"] if location == "weld_inner_face" else 1 - depth_mm / p["diameter_mm"]
    crown = location == "crown_outer_face"
    stress = p["crown_stress" if crown else "weld_stress"]
    elastic_run = profiles["D145_elastic"]
    load_part = 0.02 * mechanics.breaking_stress(p["diameter_mm"]) * np.interp(
        position, elastic_run["depth_ratio"], elastic_run["crown_range" if crown else "weld_range"])
    return float(np.interp(position, p["depth_ratio"], stress) - load_part)


LOCATIONS = ("weld_inner_face", "weld_outer_face", "crown_outer_face")
rows = []
for run in ("D76_coarse_damped", "D114", "D142_coarse", "D171"):
    p, start = profiles[run], BEFORE_PROOF[profiles[run]["diameter_mm"]]
    rows.append(["%.0f" % p["diameter_mm"], "%.3f" % start.length, "%.3f" % start.width, "%.3f" % p["length_d"],
                 "%.3f" % p["width_d"], "%.0f" % mechanics.RESIDUAL[p["diameter_mm"]][0]])
table("table_09_link_shapes", ["diameter_mm", "start_length_D", "start_width_D", "final_length_D", "final_width_D",
                               "residual_stress_inner_face_MPa"], rows)
table("table_10_mesh_study_link", ["diameter_mm", "residual stress at 3 mm (MPa)", "coarse", "base"],
      [[d, place, "%.0f" % stress_at("D%d_coarse" % d, place, 3), "%.0f" % stress_at("D%d" % d, place, 3)]
       for d in (114, 171) for place in LOCATIONS])
with open(os.path.join(DATA, "neutron_diffraction_114mm.csv"), encoding="utf-8") as f:
    table("table_11_residual_stress", ["location", "depth_mm", "measured_MPa", "uncertainty_MPa", "FE_MPa"],
          [[m["location"], m["depth_mm"], m["stress_MPa"], m["uncertainty_MPa"],
            "%.0f" % stress_at("D114", m["location"], float(m["depth_mm"]))] for m in csv.DictReader(f)])


def case(c):
    return ["%.0f" % c["diameter_mm"], "%.0f" % (100 * c["mean_load"]), c["stress_range_MPa"]]


HEAD = ["diameter_mm", "mean_load_percent_MBL", "stress_range_MPa"]
table("table_12_outside_measured_range",
      HEAD + ["share_of_life_below_13_percent", "life_ratio_with_rate_in_air", "share_of_life_above_36_percent"],
      [case(c) + ["%.0f" % (100 * c["share_below_13"]), "%.2f" % c["ratio_to_reference"]["air_below_13"],
                  "%.0f" % (100 * c["share_above_36"])]
       for c in propagation])
table("table_13_reference_lives", HEAD + ["life_cycles", "effective_dK_at_a0", "R_eff_at_a0", "share_of_life_with_negative_R_percent"],
      [case(c) + ["%.3g" % c["life"], "%.1f" % c["effective_dk_at_a0"], "%.2f" % c["ratio_at_a0"],
                  "%.0f" % (100 * c["share_negative_ratio"])] for c in propagation])
selected = [c for c in propagation if c["diameter_mm"] == 76 and c["stress_range_MPa"] == 99]
rows = [["GBLD_in_WM"] + ["%.2f" % weld_zones.resistance_factor("WM", 0.5)] * 5]
for name in propagation[0]["ratio_to_reference"]:
    values = [c["ratio_to_reference"][name] for c in propagation]
    rows.append([name] + ["%.2f" % c["ratio_to_reference"][name] for c in selected]
                + ["%.2f" % min(values), "%.2f" % max(values)])
table("table_14_sensitivity", ["changed_input", "mean_10", "mean_14", "mean_20", "minimum_all", "maximum_all"], rows)

table("table_15_weld_fields", ["zone", "strain_1e-4_80MPa", "strain_1e-4_140MPa", "stress_80MPa", "stress_140MPa"],
      [[zone] + ["%.2f" % (levels[s][zone]["strain_amplitude_equivalent"] * 1e4) for s in (80, 140)]
       + ["%.1f" % levels[s][zone]["stress_amplitude_axial"] for s in (80, 140)] for zone in ZONES])

RUN_OUT = 5e6
R4_BASE_METAL = (946.0, 0.725, -0.0449, -0.6508)            # Zarandi and Skallerud (2020)
rows = []
for stress_range, level in levels.items():
    for zone in ZONES:
        strain, maximum = level[zone]["strain_amplitude_principal"], level[zone]["stress_maximum_axial"]
        axial = level[zone]["strain_amplitude_axial"]
        rows.append([stress_range, zone, "%.3g" % strain, "%.0f" % maximum]
                    + ["%.3g" % axial]
                    + ["%.2g" % min(n, RUN_OUT) for n in (weld_zones.initiation_life(strain, zone),
                                                          weld_zones.initiation_life(axial, zone, maximum))]
                    + ["%.2g" % weld_zones.initiation_life(axial, max_stress=maximum, constants=R4_BASE_METAL)])
table("section_3_3_initiation", ["stress_range_MPa", "zone", "principal_strain_amplitude", "maximum_axial_stress_MPa",
                                 "axial_strain_amplitude", "Coffin_Manson",
                                 "Smith_Watson_Topper", "Smith_Watson_Topper_R4_constants"], rows)

table("table_16_training", ["network", "MSE", "RMSE_growth_rate", "RMSE_energy", "path_error"],
      [[name] + ["%.4f" % networks[name]["mse_standardised"]]
       + ["%.3f" % networks[name][k] for k in ("rmse_growth_rate", "rmse_energy", "rate_rmse")]
       for name in ("null", "gbld", "gbld_no_physics")])
table("table_17_zone_lives", ["zone", "1/f_GB", "direct_1e4_cycles", "NOFM_1e4_cycles", "null_1e4_cycles"],
      [[zone, "%.2f" % (1 / weld_zones.resistance_factor(zone, 0.5))]
       + ["%.2f" % (v[k] / 1e4) for k in ("gbld", "nofm", "null")]
       for zone, v in evaluation["zones"].items()])
ORDER = ("link_null", "link_null_nofm", "link_gbld", "link_gbld_nofm", "none_null", "none_gbld", "anchored_null",
         "anchored_gbld", "standard_shape_null", "air_below_13_null")
table("table_18_tests", ["model", "bias", "RMSE", "SD"],
      [[name] + ["%.2f" % evaluation["tests"][name][k] for k in ("bias", "rmse", "sd")] for name in ORDER])

ERRORS = ("slope_mean", "slope_max", "griffith_mean", "life_rms", "life_max")
rows = [["A growth law, k_GB = 0", 0, 0, 0, "", "", "%.2f" % evaluation["tests"]["link_null"]["rmse"]],
        ["B growth law, k_GB = 0.5", 0, 0, 0, 0, 0, "%.2f" % evaluation["tests"]["link_gbld"]["rmse"]]]
for label, name, model in (("C NOFM, no physics loss", "gbld_no_physics", "link_gbld_nofm_no_physics"),
                           ("D NOFM, full loss", "gbld", "link_gbld_nofm")):
    rows.append([label] + ["%.3f" % networks[name][k] for k in ERRORS] + ["%.2f" % evaluation["tests"][model]["rmse"]])
table("table_19_ablation", ["variant"] + list(ERRORS) + ["test_RMSE"], rows)

NAMES = ("weight_griffith", "weight_slope", "slope_mean", "slope_max", "griffith_mean", "rmse_growth_rate", "rate_rmse",
         "life_rms", "life_max")
FORMATS = ("%g", "%g", "%.3f", "%.2f", "%.3f", "%.4f", "%.4f", "%.3f", "%.3f")
table("table_20_loss_weights", NAMES,
      [[f % networks[name][k] for f, k in zip(FORMATS, NAMES)]
       for name in ("gbld_no_physics", "gbld_griffith_only", "gbld_slope_only", "gbld_weights_0.01", "gbld", "gbld_weights_1")])

rows = []
for name in ["range_%d" % s for s in mechanics.STRESS_RANGES] + ["diameter_140", "mean_12"]:
    left_out = read(LEFT_OUT, name + ".json")
    rows.append([name] + ["%.3f" % left_out[k] for k in ("left_out_rmse", "slope_mean", "life_rms", "life_max")])
table("table_21_leave_out", ["left_out", "RMSE_growth_rate", "slope_error", "life_rms", "life_max"], rows)
table("table_22_coverage", ["nominal_percent", "labels_percent", "tests_null_model", "tests_GBLD"],
      [[level, "%.0f" % (100 * v["labels"]), len(v["tests_null"]), len(v["tests_gbld"])] for level, v in evaluation["coverage"].items()])
table("table_23_k_GB", ["k_GB", "WM", "HAZ1", "PM", "life_ratio_WM"],
      [[k] + ["%.2f" % (1 / weld_zones.resistance_factor(z, k)) for z in ("WM", "HAZ1", "PM")]
       + ["%.2f" % weld_zones.resistance_factor("WM", k)] for k in (0, 0.25, 0.5, 1.0)])

with open(os.path.join(RESULTS, "test_lives.csv"), encoding="utf-8") as f:
    lives = list(csv.DictReader(f))
rows = []
for test, life in zip(read_tests(), lives):
    rows.append([test["number"], test["batch"], "-".join("%g" % d for d in test["diameters"]),
                 "-".join("%.3g" % (100 * m) for m in test["means"]), "%.1f" % test["stress_range"]]
                + ["%.1f" % (v / 1e3) for v in [test["cycles"]] + [float(life[k]) for k in (
                    "link_null", "link_null_shortest", "link_null_longest", "link_gbld", "none_null", "anchored_null")]]
                + [life["closed_anchored"], "%.2f" % (float(life["link_null"]) / test["cycles"])])
table("table_S1_tests", ["number", "batch", "diameter_mm", "mean_load_percent_MBL", "stress_range_MPa", "test_1e3",
                         "link_null_1e3", "link_null_shortest_1e3", "link_null_longest_1e3", "link_gbld_1e3",
                         "none_null_1e3", "anchored_null_1e3", "closed_in_anchored_case", "link_null/test"], rows)
print("%d tables written" % len(os.listdir(TABLES)))
