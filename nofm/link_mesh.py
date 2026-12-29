"""Geometry and mesh of the 1/8 model of a studless link.

The bar has diameter d. All shape values are given in units of d. The main link is in the x-y plane with its length
along y, and the section y = 0 is the weld plane. The section mesh is a half disc with a square core and a graded ring.
"""
import math
from dataclasses import dataclass

import numpy as np

CORE_SIZE, CORE_BULGE, RING_GRADING = 0.42, 0.25, 0.35   # core half-width / r, core curvature, outer / inner ring cell


@dataclass(frozen=True)
class Shape:
    bend_radius: float = 1.175     # centre line
    half_leg: float = 1.325

    @property
    def length(self):
        return 2 * (self.bend_radius + self.half_leg) + 1

    @property
    def width(self):
        return 2 * self.bend_radius + 1

    @property
    def pitch(self):
        """Distance between the centres of two links in contact."""
        return round(2 * (self.bend_radius + self.half_leg) - 1, 10)


@dataclass(frozen=True)
class Mesh:
    core: int = 8      # cells over half the core
    ring: int = 20     # cells from the core to the surface
    leg: int = 28      # cells along the straight part
    bend: int = 56     # cells along the quarter bend


STANDARD = Shape()                                   # 6.00 d x 3.35 d, shape after proof loading
BEFORE_PROOF = {                                     # estimated shapes before proof loading, diameter in mm
    76.0: Shape(1.2725, 1.145),                      # 5.84 d x 3.55 d
    114.0: Shape(1.230, 1.225),                      # 5.91 d x 3.46 d
    142.0: Shape(1.2158, 1.253),                     # 5.94 d x 3.43 d
    171.0: Shape(1.201, 1.282),                      # 5.97 d x 3.40 d
}
MESHES = {"base": Mesh(), "coarse": Mesh(5, 13, 18, 37), "fine": Mesh(10, 25, 35, 70)}


def section_mesh(mesh):
    """Mesh of the half disc with radius 1.

    Returns the nodes (xi, eta), the quadrilaterals (counter-clockwise), the nodes on eta = 0 from xi = -1 to 1,
    and the nodes on the outer arc.
    """
    n, m, s = mesh.core, mesh.ring, CORE_SIZE
    nodes, numbers = [], {}

    def add(key, point):
        if key not in numbers:
            numbers[key] = len(nodes)
            nodes.append(point)
        return numbers[key]

    def core_boundary(u):
        """Points on the core edge: left side for u <= n, top for u <= 3n, right side for u <= 4n."""
        if u <= n:
            p = np.array([-s, s * u / n])
        elif u <= 3 * n:
            p = np.array([-s + 2 * s * (u - n) / (2 * n), s])
        else:
            p = np.array([s, s * (4 * n - u) / n])
        angle = math.pi * (1 - u / (4.0 * n))
        circle = 0.5 * math.pi * s * np.array([math.cos(angle), math.sin(angle)]) / 1.25
        return (1 - CORE_BULGE) * p + CORE_BULGE * circle * np.linalg.norm(p) / max(np.linalg.norm(circle), 1e-12)

    def core_key(i, j):
        if j == 0:
            return ("ring", 0, 0) if i == 0 else ("ring", 4 * n, 0) if i == 2 * n else ("bottom", i)
        if i == 0:
            return "ring", j, 0
        if i == 2 * n:
            return "ring", 4 * n - j, 0
        if j == n:
            return "ring", n + i, 0
        return "core", i, j

    core = {}
    low_left, low_right = np.array([-s, 0.0]), np.array([s, 0.0])
    top_left, top_right = core_boundary(n), core_boundary(3 * n)
    for i in range(2 * n + 1):
        for j in range(n + 1):
            u, v = i / (2.0 * n), j / n
            bottom, top = np.array([s * (-1 + i / n), 0.0]), core_boundary(n + i)
            left, right = core_boundary(j), core_boundary(4 * n - j)
            corners = ((1 - u) * (1 - v) * low_left + u * (1 - v) * low_right + (1 - u) * v * top_left
                       + u * v * top_right)
            core[i, j] = add(core_key(i, j), (1 - v) * bottom + v * top + (1 - u) * left + u * right - corners)

    growth = RING_GRADING ** (1.0 / (m - 1))
    position = np.cumsum([0] + [growth ** k for k in range(m)])
    position = position / position[-1]
    ring = {}
    for u in range(4 * n + 1):
        angle = math.pi * (1 - u / (4.0 * n))
        inner = low_left if u == 0 else low_right if u == 4 * n else core_boundary(u)
        outer = np.array([math.cos(angle), math.sin(angle)])
        for k in range(m + 1):
            ring[u, k] = add(("ring", u, k), (1 - position[k]) * inner + position[k] * outer)

    quads = [[core[i, j], core[i + 1, j], core[i + 1, j + 1], core[i, j + 1]] for i in range(2 * n) for j in range(n)]
    quads += [[ring[u, k], ring[u, k + 1], ring[u + 1, k + 1], ring[u + 1, k]] for u in range(4 * n) for k in range(m)]
    nodes, quads = np.array(nodes), np.array(quads)
    p = nodes[quads]
    area = 0.5 * np.sum(p[:, :, 0] * np.roll(p[:, :, 1], -1, 1) - np.roll(p[:, :, 0], -1, 1) * p[:, :, 1], 1)
    quads[area < 0] = quads[area < 0][:, ::-1]

    centre_line = [ring[0, k] for k in range(m, 0, -1)] + [core[i, 0] for i in range(2 * n + 1)]
    centre_line += [ring[4 * n, k] for k in range(1, m + 1)]
    arc = [ring[u, m] for u in range(4 * n + 1)]
    return nodes, quads, np.array(centre_line), np.array(arc)


def stations(diameter, shape, mesh):
    """Sections along the centre line: point, outward normal and tangent, and the angle in the bend (deg)."""
    radius, half_leg = shape.bend_radius * diameter, shape.half_leg * diameter
    result = [dict(point=(radius, s, 0.0), normal=(1.0, 0.0, 0.0), tangent=(0.0, 1.0, 0.0), angle=0.0)
              for s in np.linspace(0, half_leg, mesh.leg + 1)]
    for angle in np.linspace(0, 0.5 * np.pi, mesh.bend + 1)[1:]:
        c, s = math.cos(angle), math.sin(angle)
        result.append(dict(point=(radius * c, half_leg + radius * s, 0.0), normal=(c, s, 0.0), tangent=(-s, c, 0.0),
                           angle=math.degrees(angle)))
    return result


def link_nodes(diameter, shape, mesh):
    """Node coordinates (section, node of the section, xyz) and the mesh of the section."""
    r = 0.5 * diameter
    nodes, quads, centre_line, arc = section_mesh(mesh)
    path = stations(diameter, shape, mesh)
    x = np.zeros((len(path), len(nodes), 3))
    for k, station in enumerate(path):
        x[k] = (np.array(station["point"]) + r * nodes[:, :1] * np.array(station["normal"])
                + r * nodes[:, 1:2] * np.array([0, 0, 1.0]))
    return x, path, nodes, quads, centre_line, arc
