"""Growth-rate factor 1/f_GB (k_GB = 0.5) when one adopted input is replaced by a published value.

The mean boundary density over the ten zones is recalculated in every case.
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from nofm import weld_zones as wz

HAZ = ["HAZ1", "HAZ2", "HAZ3", "HAZ4"]
SIZE, HIGH = 0, 2        # position in DESCRIPTORS
CASES = {
    "adopted values": [],
    "HAZ1 grain size 37 um (Kim et al., 2011)": [("HAZ1", SIZE, 37.0)],
    "HAZ1 grain size 75 um (Bai et al., 2024)": [("HAZ1", SIZE, 75.0)],
    "HAZ4 grain size 8 um (Kim et al., 2011)": [("HAZ4", SIZE, 8.0)],
    "PM grain size 13 um (Cheng et al., 2015)": [("PM", SIZE, 13.0)],
    "WM high-angle fraction 0.241 (Li et al., 2023)": [("WM", HIGH, 0.241)],
    "WM high-angle fraction 0.463 (Li et al., 2023)": [("WM", HIGH, 0.463)],
    "HAZ high-angle fraction 0.77 (from Bai et al., 2024)": [(zone, HIGH, 0.77) for zone in HAZ],
}
adopted = dict(wz.DESCRIPTORS)
result = {}
for name, changes in CASES.items():
    wz.DESCRIPTORS.update(adopted)
    for zone, position, value in changes:
        row = list(wz.DESCRIPTORS[zone])
        row[position] = value
        wz.DESCRIPTORS[zone] = tuple(row)
    rho = {zone: wz.boundary_density(zone) for zone in wz.ZONES}
    mean = sum(rho.values()) / len(rho)
    result[name] = {zone: round(math.exp(-0.5 * (rho[zone] - rho["PM"]) / mean), 2) for zone in ["WM"] + HAZ + ["PM"]}
    print(f"{name:55s}", result[name])
wz.DESCRIPTORS.update(adopted)
with open(os.path.join(ROOT, "results", "grain_values.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=1)
