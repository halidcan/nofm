# -*- coding: utf-8 -*-
"""Reads the result files of the link model and saves the nodal results (run with Abaqus Python).

abaqus python extract_link.py D114 D171

The result file is opened read-only. For the last frame of every step the stress and the equivalent plastic strain are
averaged at the nodes, and the displacement and the reaction force are stored. The ratio of the reaction force on the
weld plane to the applied load is printed as a check of equilibrium.

Input: link_<run>.odb and link_<run>.json. Output: link_<run>_fields.npz.
"""
from __future__ import print_function

import json
import sys

import numpy as np
from abaqusConstants import ELEMENT_NODAL, NODAL
from odbAccess import openOdb


def connectivity(instance):
    table = np.zeros((max(e.label for e in instance.elements) + 1, 8), dtype=int)
    for e in instance.elements:
        if len(e.connectivity) == 8:
            table[e.label] = e.connectivity
    return table


def nodal_mean(field, n_max, table):
    """Mean of the element values at every node. The row number is the node label."""
    total, count = None, np.zeros(n_max + 1)
    for block in field.getSubset(position=ELEMENT_NODAL).bulkDataBlocks:
        data = np.asarray(block.data, dtype=float)
        if data.ndim == 1:
            data = data[:, None]
        labels = getattr(block, "nodeLabels", None)
        if labels is None or len(labels) != len(data):
            # without node labels the values follow the connectivity, eight per element
            elements = np.asarray(block.elementLabels)
            if len(elements) == len(data):
                elements = elements[::8]
            if len(elements) * 8 != len(data):
                raise RuntimeError("unexpected block: %d values, %d elements" % (len(data), len(elements)))
            labels = table[elements].ravel()
        labels = np.asarray(labels)
        if total is None:
            total = np.zeros((n_max + 1, data.shape[1]))
        for c in range(data.shape[1]):
            total[:, c] += np.bincount(labels, weights=data[:, c], minlength=n_max + 1)
        count += np.bincount(labels, minlength=n_max + 1)
    return total / np.maximum(count, 1.0)[:, None]


def nodal_values(field, n_max):
    result = np.zeros((n_max + 1, 3))
    for block in field.getSubset(position=NODAL).bulkDataBlocks:
        labels = np.asarray(block.nodeLabels)
        valid = labels <= n_max
        result[labels[valid]] = np.asarray(block.data, dtype=float)[valid]
    return result


def extract(run):
    job = "link_" + run
    with open(job + ".json") as f:
        info = json.load(f)
    n_nodes = int(info["nodes"])
    n_max = n_nodes + 1                      # the last node is the reference point
    odb = openOdb(job + ".odb", readOnly=True)
    try:
        instance = odb.rootAssembly.instances[list(odb.rootAssembly.instances.keys())[0]]
        table = connectivity(instance)
        xyz = np.zeros((n_max + 1, 3))
        for node in instance.nodes:
            if node.label <= n_max:
                xyz[node.label] = node.coordinates
        weld_plane = np.where(np.abs(xyz[1:n_nodes // 2 + 1, 1]) < 1e-6)[0] + 1
        saved = {"xyz": xyz}
        for name in odb.steps.keys():
            fields = odb.steps[name].frames[-1].fieldOutputs
            reaction = nodal_values(fields["RF"], n_max)
            saved["S_" + name] = nodal_mean(fields["S"], n_max, table).astype(np.float32)
            saved["U_" + name] = nodal_values(fields["U"], n_max).astype(np.float32)
            saved["RF_" + name] = reaction.astype(np.float32)
            if "PEEQ" in fields.keys():
                saved["PEEQ_" + name] = nodal_mean(fields["PEEQ"], n_max, table).astype(np.float32)[:, 0]
            if name in info["steps"]:
                applied = info["steps"][name] * info["breaking_load_kN"] * 1e3 / 4.0
                print("%-8s reaction / applied load = %.4f" % (name, abs(reaction[weld_plane, 1].sum()) / applied))
        np.savez_compressed(job + "_fields.npz", **saved)
    finally:
        odb.close()


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        extract(argument)
