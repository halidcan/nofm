# -*- coding: utf-8 -*-
"""Reads the result file of the weld model (run with Abaqus Python).

abaqus python extract_weld.py weld_280_base

<job>_fields.npz   mesh, zones, and S, LE and PEEQ at the integration points at the ends of cycles 14 and 15
<job>.json         strain and stress amplitudes of cycle 15 at the governing point of every zone, i.e. the integration
                   point with the largest equivalent strain amplitude, and the loops of WM, HAZ1 and HAZ3

The result file is opened read-only.
"""
from __future__ import print_function

import json
import sys

import numpy as np
from abaqusConstants import INTEGRATION_POINT
from odbAccess import openOdb

ZONES = ["WM", "HAZ1", "HAZ2", "HAZ3", "HAZ4", "TZ1", "TZ2", "TZ3", "TZ4", "PM"]
LOOP_ZONES = ("WM", "HAZ1", "HAZ3")
is_member = getattr(np, "isin", None) or np.in1d      # name of the function depends on the numpy version


def flat(items):
    """Members of an assembly set, which are grouped by instance in some versions."""
    return items[0] if len(items) and hasattr(items[0], "__len__") else items


def point_values(field):
    """Element labels, integration points and values of a field."""
    elements, points, data = [], [], []
    for block in field.getSubset(position=INTEGRATION_POINT).bulkDataBlocks:
        elements.append(np.array(block.elementLabels))
        points.append(np.array(block.integrationPoints))
        data.append(np.array(block.data, dtype=float).reshape(len(elements[-1]), -1))
    return np.concatenate(elements), np.concatenate(points), np.concatenate(data)


def tensors(data, shear_factor):
    """Full tensors from the components 11, 22, 33 and 12."""
    t = np.zeros((len(data), 3, 3))
    for i in range(3):
        t[:, i, i] = data[:, i]
    t[:, 0, 1] = t[:, 1, 0] = shear_factor * data[:, 3]
    return t


def von_mises(t, factor):
    deviator = t - np.trace(t, axis1=1, axis2=2)[:, None, None] / 3.0 * np.eye(3)
    return np.sqrt(factor * (deviator ** 2).sum(axis=(1, 2)))


def main(job):
    odb = openOdb(job + ".odb", readOnly=True)
    instance = odb.rootAssembly.instances["WELD_BAR-1"]
    saved = {
        "node": np.array([n.label for n in instance.nodes]),
        "xy": np.array([[float(c) for c in n.coordinates[:2]] for n in instance.nodes]),
        "element": np.array([e.label for e in instance.elements]),
        "connectivity": np.array([list(e.connectivity) + [0] * (8 - len(e.connectivity)) for e in instance.elements]),
    }
    for zone in ZONES:
        members = flat(odb.rootAssembly.elementSets["ZONE_" + zone].elements)
        saved["zone_" + zone] = np.array([e.label for e in members])
    for cycle in (14, 15):
        for direction in ("UP", "DOWN"):
            step = "CYCLE%d_%s" % (cycle, direction)
            fields = odb.steps[step].frames[-1].fieldOutputs
            for name in ("S", "LE", "PEEQ"):
                elements, points, saved["%s_%s" % (name, step)] = point_values(fields[name])
    saved["point_element"], saved["point_number"] = elements, points
    np.savez_compressed(job + "_fields.npz", **saved)

    strain = tensors((saved["LE_CYCLE15_UP"] - saved["LE_CYCLE15_DOWN"]) / 2, 0.5)
    stress = tensors((saved["S_CYCLE15_UP"] - saved["S_CYCLE15_DOWN"]) / 2, 1.0)
    equivalent, mises = von_mises(strain, 2.0 / 3.0), von_mises(stress, 1.5)
    result, governing = {}, {}
    for zone in ZONES:
        rows = np.where(is_member(elements, saved["zone_" + zone]))[0]
        k = governing[zone] = rows[equivalent[rows].argmax()]
        result[zone] = {
            "element": int(elements[k]), "point": int(points[k]),
            "strain_amplitude_equivalent": float(equivalent[k]),
            "strain_amplitude_principal": float(np.linalg.eigvalsh(strain[k]).max()),
            "strain_amplitude_axial": float(strain[k, 1, 1]),
            "stress_amplitude_mises": float(mises[k]),
            "stress_amplitude_axial": float(stress[k, 1, 1]),
            "stress_maximum_axial": float(saved["S_CYCLE15_UP"][k, 1]),
            "peeq_range": float(abs(saved["PEEQ_CYCLE15_UP"][k, 0] - saved["PEEQ_CYCLE15_DOWN"][k, 0])),
        }
        if zone in LOOP_ZONES:
            result[zone]["loop_strain"], result[zone]["loop_stress"] = [], []
    for step in ("CYCLE15_UP", "CYCLE15_DOWN"):
        for frame in odb.steps[step].frames:
            stress_now, strain_now = (point_values(frame.fieldOutputs[name])[2] for name in ("S", "LE"))
            for zone in LOOP_ZONES:
                result[zone]["loop_strain"].append(float(strain_now[governing[zone], 1]))
                result[zone]["loop_stress"].append(float(stress_now[governing[zone], 1]))
    odb.close()
    with open(job + ".json", "w") as f:
        json.dump(result, f, indent=1)
    print("%s: %d elements" % (job, len(saved["element"])))


if __name__ == "__main__":
    main(sys.argv[-1])
