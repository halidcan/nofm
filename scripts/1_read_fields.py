"""Reads the finite-element fields in raw_fields and writes the profiles used in the calculations.

The files in raw_fields are large and are stored separately. This step can be skipped, since its results are in
data/link_model and data/weld_model.
"""
import json
import os

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from _paths import DATA, ROOT
from nofm.link_mesh import BEFORE_PROOF, MESHES, STANDARD, link_nodes
from nofm.mechanics import breaking_stress
from nofm.weld_zones import ZONES

RAW = os.path.join(ROOT, "raw_fields")
LINKS = {
    "D76_coarse_damped": (76.0, BEFORE_PROOF[76.0], "coarse"),
    "D114": (114.0, BEFORE_PROOF[114.0], "base"),
    "D142_coarse": (142.0, BEFORE_PROOF[142.0], "coarse"),
    "D171": (171.0, BEFORE_PROOF[171.0], "base"),
    "D114_coarse": (114.0, BEFORE_PROOF[114.0], "coarse"),
    "D171_coarse": (171.0, BEFORE_PROOF[171.0], "coarse"),
    "D171_coarse_damped": (171.0, BEFORE_PROOF[171.0], "coarse"),
    "D76_standard": (76.0, STANDARD, "base"),
    "D171_standard": (171.0, STANDARD, "base"),
    "D145_elastic": (145.0, STANDARD, "base"),
    "D145_elastic_coarse": (145.0, STANDARD, "coarse"),
    "D145_elastic_fine": (145.0, STANDARD, "fine"),
}


def save(name, content):
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as f:
        json.dump(content, f, indent=1)


def longitudinal_stress(s, tangent):
    """Normal stress on the section, t.S.t, from the components 11, 22, 33, 12, 13 and 23."""
    a, b, c = tangent[..., 0], tangent[..., 1], tangent[..., 2]
    return (s[..., 0] * a * a + s[..., 1] * b * b + s[..., 2] * c * c
            + 2 * (s[..., 3] * a * b + s[..., 4] * a * c + s[..., 5] * b * c))


# link model
profiles = {}
for run, (diameter, shape, mesh_name) in LINKS.items():
    mesh = MESHES[mesh_name]
    x, path, section, _, centre_line, _ = link_nodes(diameter, shape, mesh)
    n_sections, n_section = x.shape[:2]
    count = n_sections * n_section
    field = np.load(os.path.join(RAW, "link_%s_fields.npz" % run))
    if abs(field["xyz"][1:count + 1] - x.reshape(-1, 3)).max() > 1e-3:
        raise ValueError("the mesh does not agree with the results of link_" + run)
    tangent = np.array([p["tangent"] for p in path])[:, None, :]
    angle = np.array([p["angle"] for p in path])
    nominal = breaking_stress(diameter)

    def plane_stress(step):
        """Longitudinal stress on the symmetry plane z = 0 (section, position from the inner to the outer face)."""
        s = field["S_" + step][1:count + 1].reshape(n_sections, n_section, 6)
        return longitudinal_stress(s, tangent)[:, centre_line]

    result = {"diameter_mm": diameter, "depth_ratio": ((1 + section[centre_line, 0]) / 2).tolist()}
    if "S_EL10" in field.files:
        stress = (plane_stress("EL25") - plane_stress("EL10")) / (0.15 * nominal)
        inner_bend = np.where((angle > 2) & (angle < 30))[0]
        station = inner_bend[stress[inner_bend, 0].argmax()]
        result.update(weld_range=stress[0].tolist(), crown_range=stress[-1].tolist(),
                      inner_bend_maximum=float(stress[station, 0]), inner_bend_angle=float(angle[station]))
    else:
        stress = plane_stress("UNLOAD")
        u = field["U_UNLOAD"][1:count + 1].reshape(n_sections, n_section, 3)
        outer = centre_line[-1]
        result.update(weld_stress=stress[0].tolist(), crown_stress=stress[-1].tolist(),
                      length_d=float(shape.length + 2 * u[-1, outer, 1] / diameter),
                      width_d=float(shape.width + 2 * u[0, outer, 0] / diameter))
        if run == "D114":
            position = (x + u)[:, centre_line, :2] / diameter
            np.savez_compressed(os.path.join(DATA, "link_model", "stress_map_114.npz"),
                                position=position.astype(np.float32), stress=stress.astype(np.float32))
    profiles[run] = result
    print("link", run)
save("link_model/profiles.json", profiles)


# weld model, mesh study at a stress range of 140 MPa
def shape_functions_8(r, s):
    return np.array([-(1 - r) * (1 - s) * (1 + r + s) / 4, -(1 + r) * (1 - s) * (1 - r + s) / 4,
                     -(1 + r) * (1 + s) * (1 - r - s) / 4, -(1 - r) * (1 + s) * (1 + r - s) / 4,
                     (1 - r * r) * (1 - s) / 2, (1 + r) * (1 - s * s) / 2,
                     (1 - r * r) * (1 + s) / 2, (1 - r) * (1 - s * s) / 2])


def shape_functions_6(r, s):
    t = 1 - r - s
    return np.array([t * (2 * t - 1), r * (2 * r - 1), s * (2 * s - 1), 4 * r * t, 4 * r * s, 4 * s * t])


GAUSS = np.sqrt(0.6)
POINTS_8 = [(r, s) for s in (-GAUSS, 0, GAUSS) for r in (-GAUSS, 0, GAUSS)]
POINTS_6 = [(1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)]


def equivalent(t, shear, factor):
    """Von Mises value of the components 11, 22, 33 and the tensor shear component."""
    deviator = t[:, :3] - t[:, :3].mean(1, keepdims=True)
    return np.sqrt(factor * ((deviator ** 2).sum(1) + 2 * shear * shear))


def weld_fields(mesh_name):
    z = np.load(os.path.join(RAW, "weld_280_%s_fields.npz" % mesh_name))
    xy = np.zeros((z["node"].max() + 1, 2))
    xy[z["node"]] = z["xy"]
    row = {e: i for i, e in enumerate(z["element"])}
    element, number = z["point_element"], z["point_number"]
    nodes = z["connectivity"][[row[e] for e in element]]
    corners, quadrilateral = xy[nodes], nodes[:, 6] > 0
    position = np.zeros((len(element), 2))
    for points, function, size, selected in ((POINTS_8, shape_functions_8, 8, quadrilateral),
                                             (POINTS_6, shape_functions_6, 6, ~quadrilateral)):
        for k, point in enumerate(points):
            m = selected & (number == k + 1)
            position[m] = np.einsum("j,ijk->ik", function(*point), corners[m][:, :size])
    strain = (z["LE_CYCLE15_UP"].astype(float) - z["LE_CYCLE15_DOWN"]) / 2
    stress = (z["S_CYCLE15_UP"].astype(float) - z["S_CYCLE15_DOWN"]) / 2
    zone = {name: np.isin(element, z["zone_" + name]) for name in ZONES}
    return {"elements": len(z["element"]), "position": position, "zone": zone,
            "strain": equivalent(strain, strain[:, 3] / 2, 2 / 3), "stress": stress[:, 1]}


def value_at(fields, name, zone, point):
    """Linear interpolation at a point from the integration points of the zone within 1.5 mm."""
    rows = np.where(fields["zone"][zone])[0]
    distance = np.hypot(*(fields["position"][rows] - point).T)
    near = rows[distance < 1.5]
    value = np.nan
    if len(near) > 3:
        value = float(LinearNDInterpolator(fields["position"][near], fields[name][near])(point)[0])
    return float(fields[name][rows[distance.argmin()]]) if np.isnan(value) else value


welds = {name: weld_fields(name) for name in ("coarse", "base", "fine")}
study = {"elements": {name: f["elements"] for name, f in welds.items()}, "zones": {}}
base = welds["base"]
for zone in ZONES:
    rows = np.where(base["zone"][zone])[0]
    governing = base["position"][rows[base["strain"][rows].argmax()]]
    study["zones"][zone] = {"position_mm": governing.tolist()}
    for field_name in ("strain", "stress"):
        study["zones"][zone][field_name] = {name: value_at(f, field_name, zone, governing) for name, f in welds.items()}
save("weld_model/mesh_study.json", study)

# mesh of Figure 3
z = np.load(os.path.join(RAW, "weld_280_base_fields.npz"))
number = np.full(z["node"].max() + 1, -1)
number[z["node"]] = np.arange(len(z["node"]))
zone_index = np.zeros(len(z["element"]), dtype=np.int8)
for i, zone in enumerate(ZONES):
    zone_index[np.isin(z["element"], z["zone_" + zone])] = i
connectivity = np.where(z["connectivity"] > 0, number[z["connectivity"]], -1)
np.savez_compressed(os.path.join(DATA, "weld_model", "mesh.npz"), xy=z["xy"].astype(np.float32),
                    connectivity=connectivity.astype(np.int32), zone=zone_index)
print("weld model")
