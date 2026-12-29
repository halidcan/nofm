"""Writes the Abaqus input files of the link model (Section 3.2.2).

The model has one eighth of a studless link and one eighth of the next link. Symmetry planes are x = 0, z = 0 and the
weld plane y = 0. The tension is applied at the middle section of the next link through a reference point, which carries
one quarter of the chain load. No crack and no separate weld zones are modelled.

python abaqus/link_3d/make_link_deck.py            all runs
python abaqus/link_3d/make_link_deck.py D76 D142   selected runs

The files link_<run>.inp and link_<run>.json are written to abaqus/link_3d/jobs.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from nofm.link_mesh import BEFORE_PROOF, MESHES, STANDARD, link_nodes
from nofm.mechanics import breaking_load

# combined isotropic-kinematic hardening of R4 parent metal, Zarandi and Skallerud (2020)
E, NU, YIELD_0, C_KIN, GAMMA, Q_INF, B_ISO = 207000.0, 0.3, 546.0, 536565.0, 1500.0, -227.0, 3.1

PROOF = [("PROOF", 0.70), ("UNLOAD", 0.02), ("C1MAX", 0.25), ("C1MIN", 0.15)]      # load as a fraction of the MBL
PROOF_TWO_CYCLES = PROOF + [("C2MAX", 0.25), ("C2MIN", 0.15)]
ELASTIC = [("EL10", 0.10), ("EL25", 0.25)]

# run: diameter (mm), shape, friction, mesh, plasticity, load steps
# runs with the ending _damped use the automatic stabilisation of Abaqus during proof loading and unloading
RUNS = {
    "D76_coarse_damped": (76.0, BEFORE_PROOF[76.0], 0.3, "coarse", True, PROOF),
    "D114": (114.0, BEFORE_PROOF[114.0], 0.3, "base", True, PROOF),
    "D142_coarse": (142.0, BEFORE_PROOF[142.0], 0.3, "coarse", True, PROOF),
    "D171": (171.0, BEFORE_PROOF[171.0], 0.3, "base", True, PROOF),
    "D114_coarse": (114.0, BEFORE_PROOF[114.0], 0.3, "coarse", True, PROOF),
    "D171_coarse": (171.0, BEFORE_PROOF[171.0], 0.3, "coarse", True, PROOF),
    "D171_coarse_damped": (171.0, BEFORE_PROOF[171.0], 0.3, "coarse", True, PROOF),
    "D76_standard": (76.0, STANDARD, 0.0, "base", True, PROOF_TWO_CYCLES),
    "D171_standard": (171.0, STANDARD, 0.0, "base", True, PROOF_TWO_CYCLES),
    "D145_elastic": (145.0, STANDARD, 0.0, "base", False, ELASTIC),
    "D145_elastic_coarse": (145.0, STANDARD, 0.0, "coarse", False, ELASTIC),
    "D145_elastic_fine": (145.0, STANDARD, 0.0, "fine", False, ELASTIC),
}


def corner_volumes(x, elements):
    """Triple product of the edges at every corner of the bricks. All values are positive in a valid mesh."""
    p = x[elements]
    neighbours = ((1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7), (7, 5, 0), (4, 6, 1), (5, 7, 2), (6, 4, 3))
    return np.array([np.einsum("ij,ij->i", np.cross(p[:, a] - p[:, c], p[:, b] - p[:, c]), p[:, e] - p[:, c])
                     for c, (a, b, e) in enumerate(neighbours)])


def write_deck(run, folder):
    diameter, shape, friction, mesh_name, plastic, steps = RUNS[run]
    mesh = MESHES[mesh_name]
    x, path, _, quads, centre_line, _ = link_nodes(diameter, shape, mesh)
    n_sections, n_section = x.shape[:2]
    index = np.arange(n_sections * n_section).reshape(n_sections, n_section)
    elements = np.array([np.concatenate([index[k][q], index[k + 1][q]]) for k in range(n_sections - 1) for q in quads])

    main = x.reshape(-1, 3)
    if (corner_volumes(main, elements) <= 0).any():
        elements = elements[:, [0, 3, 2, 1, 4, 7, 6, 5]]
    pitch = shape.pitch * diameter
    neighbour = np.column_stack([main[:, 2], pitch - main[:, 1], main[:, 0]])
    for link in (main, neighbour):
        if (corner_volumes(link, elements) <= 0).any():
            raise ValueError("element with zero or negative volume")

    n, n_elements = len(main), len(elements)
    reference = 2 * n + 1
    sets = {
        "M_YSYM": index[0], "M_XSYM": index[-1], "M_ZSYM": index[:, centre_line],
        "N_XSYM": index[:, centre_line] + n, "N_ZSYM": index[-1] + n, "N_LOAD": index[0] + n,
    }
    symmetry = "M_YSYM, 2, 2\nM_XSYM, 1, 1\nM_ZSYM, 3, 3\nN_XSYM, 1, 1\nN_ZSYM, 3, 3\nRP, 1, 1\nRP, 3, 6"
    output = ("*Output, field, frequency=1000\n*Node Output\nU, RF\n*Element Output, directions=YES\nS, LE, PE, PEEQ\n"
              "*Contact Output\nCSTRESS\n*Output, history\n*Node Output, nset=RP\nU2, RF2, CF2\n*End Step")
    load = breaking_load(diameter)

    lines = ["*Heading\nStudless link, d = %.1f mm, MBL = %.0f kN" % (diameter, load),
             "*Preprint, echo=NO, model=NO, history=NO, contact=NO", "*Node"]
    for i, p in enumerate(np.vstack([main, neighbour])):
        lines.append("%d, %.6f, %.6f, %.6f" % (i + 1, p[0], p[1], p[2]))
    lines.append("*Node\n%d, 0.0, %.6f, 0.0" % (reference, pitch))
    lines.append("*Nset, nset=RP\n%d" % reference)
    for name, first_element, first_node in (("MAIN", 1, 1), ("NEIGH", n_elements + 1, n + 1)):
        lines.append("*Element, type=C3D8I, elset=%s" % name)
        for e, nodes in enumerate(elements):
            lines.append("%d, " % (e + first_element) + ", ".join(str(i + first_node) for i in nodes))
    for name, members in sets.items():
        members = (members.ravel() + 1).tolist()
        lines.append("*Nset, nset=%s" % name)
        lines += [", ".join(str(i) for i in members[k:k + 16]) for k in range(0, len(members), 16)]
    lines.append("*Solid Section, elset=MAIN, material=R4_PM\n*Solid Section, elset=NEIGH, material=R4_PM")
    lines.append("*Material, name=R4_PM\n*Elastic\n%.1f, %.2f" % (E, NU))
    if plastic:
        lines.append("*Plastic, hardening=COMBINED, datatype=PARAMETERS, number backstresses=1")
        lines.append("%.1f, %.1f, %.1f" % (YIELD_0, C_KIN, GAMMA))
        lines.append("*Cyclic Hardening, parameters\n%.1f, %.1f, %.2f" % (YIELD_0, Q_INF, B_ISO))
    lines.append("*Kinematic Coupling, ref node=RP\nN_LOAD, 2, 2")
    lines.append("*Surface Interaction, name=CONTPROP\n*Friction\n%.3f" % friction)
    lines.append("*Contact\n*Contact Inclusions, ALL EXTERIOR\n*Contact Property Assignment\n , , CONTPROP")
    lines.append("*Boundary\n" + symmetry)

    # the next link is moved by 0.001 d to close the contact, and the load is applied afterwards
    lines.append("*Step, name=CONTACT, nlgeom=YES, inc=1000\n*Static\n0.1, 1., 1e-6, 0.5")
    lines.append("*Boundary\nRP, 2, 2, %.6f" % (0.001 * diameter))
    lines.append(output)
    for i, (name, fraction) in enumerate(steps):
        if run.endswith("_damped") and name in ("PROOF", "UNLOAD"):
            lines.append("*Step, name=%s, nlgeom=YES, inc=3000" % name)
            lines.append("*Static, stabilize, allsdtol=0.05" + (", continue=YES" if name == "UNLOAD" else ""))
            lines.append("0.05, 1., 1e-8, 0.05\n*Energy Print, frequency=20")
        else:
            lines.append("*Step, name=%s, nlgeom=YES, inc=1000\n*Static\n0.05, 1., 1e-6, 0.1" % name)
        if i == 0:
            lines.append("*Boundary, op=NEW\n" + symmetry)
        lines.append("*Cload, op=NEW\nRP, 2, %.3f" % (fraction * load * 1e3 / 4.0))
        lines.append(output)

    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "link_%s.inp" % run), "w", newline="\r\n") as f:
        f.write("\n".join(lines) + "\n")
    info = {"diameter_mm": diameter, "length_d": shape.length, "width_d": shape.width, "friction": friction,
            "breaking_load_kN": load, "steps": dict(steps), "nodes": 2 * n, "elements": 2 * n_elements}
    with open(os.path.join(folder, "link_%s.json" % run), "w") as f:
        json.dump(info, f, indent=1)
    print("link_%s: %d elements, MBL %.0f kN" % (run, 2 * n_elements, load))


if __name__ == "__main__":
    for run_name in sys.argv[1:] or RUNS:
        write_deck(run_name, os.path.join(HERE, "jobs"))
