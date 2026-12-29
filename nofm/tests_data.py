"""Reads the 29 full-scale tests and evaluates a life model at the test conditions."""
import csv
import math
import os

import numpy as np

from .mechanics import DATA, breaking_stress


def read_tests():
    """For VIC-R4 only the ranges of diameter and mean load are known, and all four end values are kept."""
    tests = []
    with open(os.path.join(DATA, "full_scale_tests.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stress_range = float(row["stress_range_MPa"])
            diameters = sorted({float(row["diameter_min_mm"]), float(row["diameter_max_mm"])})
            means = sorted({float(row["mean_load_min_percent_MBL"]) / 100, float(row["mean_load_max_percent_MBL"]) / 100})
            tests.append({
                "number": int(row["number"]), "batch": row["batch"], "stress_range": stress_range,
                "cycles": float(row["cycles_to_failure"]), "diameters": diameters, "means": means,
                "conditions": [(d, stress_range, m) for d in diameters for m in means
                               if m * breaking_stress(d) - stress_range / 2 > 0],
            })
    return tests


def life_at_test(test, model):
    """Geometric mean, minimum and maximum life over the possible conditions of a test. model(diameter, range, mean)."""
    lives = [model(*condition) for condition in test["conditions"]]
    return float(np.exp(np.mean(np.log(lives)))), min(lives), max(lives)


def error_statistics(calculated, measured):
    """Bias, RMSE and standard deviation of log10(calculated life / test life)."""
    e = [math.log10(c / n) for c, n in zip(calculated, measured)]
    return {"bias": float(np.mean(e)), "rmse": float(np.sqrt(np.mean(np.square(e)))), "sd": float(np.std(e, ddof=1)),
            "tests": len(e)}
