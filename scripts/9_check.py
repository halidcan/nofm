"""Compares the results with the values printed in the paper. Every line should end with ok."""
import json
import os

from _paths import LEFT_OUT, NETWORKS, RESULTS


def read(*path):
    with open(os.path.join(*path), encoding="utf-8") as f:
        return json.load(f)


evaluation = read(RESULTS, "evaluation.json")
study = {(c["diameter_mm"], c["mean_load"], c["stress_range_MPa"]): c for c in read(RESULTS, "propagation_study.json")}
null, gbld, no_physics = (read(NETWORKS, name + ".json") for name in ("null", "gbld", "gbld_no_physics"))
tests, reference = evaluation["tests"], study[76.0, 0.20, 99]

# description, calculated value, value in the paper, half a unit of the last printed digit
CHECKS = [
    ("Table 13, life at 76 mm, 20 %, 99 MPa (1e4 cycles)", reference["life"] / 1e4, 4.1, 0.05),
    ("Table 13, life at 171 mm, 10 %, 66 MPa (1e4 cycles)", study[171.0, 0.10, 66]["life"] / 1e4, 30.7, 0.05),
    ("Table 12, share above 36 MPa sqrt(m), 171 mm, 20 %, 132 MPa", study[171.0, 0.20, 132]["share_above_36"], 0.62, 0.005),
    ("Table 12, share above 36 MPa sqrt(m), 76 mm, 10 %, 66 MPa", study[76.0, 0.10, 66]["share_above_36"], 0.05, 0.005),
    ("Table 14, anchored residual stress, 20 %", reference["ratio_to_reference"]["anchored_residual_stress"], 2.53, 0.005),
    ("Table 14, proof load on the standard shape, 76 mm, 10 %",
     study[76.0, 0.10, 99]["ratio_to_reference"]["standard_start_shape"], 1.22, 0.005),
    ("Table 16, validation RMSE, k_GB = 0 (dex)", null["rmse_growth_rate"], 0.059, 0.0005),
    ("Table 16, path error, k_GB = 0.5 (dex)", gbld["rate_rmse"], 0.015, 0.0005),
    ("Table 17, HAZ1, NOFM (1e4 cycles)", evaluation["zones"]["HAZ1"]["nofm"] / 1e4, 2.0, 0.05),
    ("Table 18, reference case, bias (dex)", tests["link_null"]["bias"], -0.61, 0.005),
    ("Table 18, reference case, SD (dex)", tests["link_null"]["sd"], 0.19, 0.005),
    ("Table 18, proof load on the standard shape, bias (dex)", tests["standard_shape_null"]["bias"], -0.76, 0.005),
    ("Table 18, GBLD, NOFM, bias (dex)", tests["link_gbld_nofm"]["bias"], -0.82, 0.005),
    ("Table 18, no residual stress, bias (dex)", tests["none_null"]["bias"], -0.94, 0.005),
    ("Table 18, anchored residual stress, bias (dex)", tests["anchored_null"]["bias"], 0.08, 0.005),
    ("Table 18, rate in air at low dK, bias (dex)", tests["air_below_13_null"]["bias"], -0.09, 0.005),
    ("Table 18, rate in air at low dK, SD (dex)", tests["air_below_13_null"]["sd"], 0.52, 0.005),
    ("Section 4.4, SD about the S-N line (dex)", evaluation["sn_line_sd"], 0.20, 0.005),
    ("Table 19, slope error with physics loss", gbld["slope_mean"], 0.021, 0.0005),
    ("Table 19, slope error without physics loss", no_physics["slope_mean"], 0.061, 0.0005),
    ("Table 19, maximum life error (dex)", gbld["life_max"], 0.071, 0.0005),
    ("Table 20, slope error, both weights 1", read(NETWORKS, "gbld_weights_1.json")["slope_mean"], 0.007, 0.0005),
    ("Table 21, 40 MPa left out, maximum life error (dex)", read(LEFT_OUT, "range_40.json")["life_max"], 0.124, 0.0005),
    ("Table 21, 140 mm left out, maximum life error (dex)", read(LEFT_OUT, "diameter_140.json")["life_max"], 0.065, 0.0005),
    ("Table 22, coverage of the labels at 95 %", evaluation["coverage"]["95"]["labels"], 0.70, 0.005),
    ("Table 22, coverage of the tests at 95 %", len(evaluation["coverage"]["95"]["tests_gbld"]), 0, 0),
    ("Table 22, tests in the 95 % band, null model", len(evaluation["coverage"]["95"]["tests_null"]), 3, 0),
]
failed = 0
for text, value, printed, tolerance in CHECKS:
    good = abs(value - printed) <= tolerance * 1.0001
    failed += not good
    print("%-56s %8.4f %8g  %s" % (text, value, printed, "ok" if good else "DIFFERENT"))
print("all values agree with the paper" if not failed else "%d values differ from the paper" % failed)
