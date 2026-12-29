# -*- coding: utf-8 -*-
"""Two-dimensional plane-strain model of the weld (Section 3.2.1).

abaqus cae noGUI=weld_model.py -- 280 base
abaqus cae noGUI=weld_model.py -- 280 fine

First argument: maximum nominal stress in MPa. The stress ratio is 0.5, so that 140 to 280 MPa correspond to stress
ranges of 70 to 140 MPa. Second argument: base, coarse (sizes x 2) or fine (sizes x 0.5).

One quarter of the longitudinal section is modelled, with the weld plane at y = 0 and the bar axis at x = 0. The weld
zones are bands of 0.5 mm parallel to the weld plane. A groove of radius 4 mm is placed on the weld plane.
The job weld_<stress>_<mesh> is written, run for 15 cycles and closed.
"""
import sys

import mesh as abaqus_mesh
import regionToolset
from abaqus import mdb
from abaqusConstants import *

MAX_STRESS = float(sys.argv[-2])
MESH = sys.argv[-1]
SIZE_FACTOR = {"base": 1.0, "coarse": 2.0, "fine": 0.5}[MESH]
JOB = "weld_%d_%s" % (int(MAX_STRESS), MESH)

# geometry (mm)
RADIUS, HALF_LENGTH, NOTCH, BAND = 30.0, 30.0, 4.0, 0.5
ZONES = ["WM", "HAZ1", "HAZ2", "HAZ3", "HAZ4", "TZ1", "TZ2", "TZ3", "TZ4", "PM"]
LIMITS = {zone: (i * BAND, (i + 1) * BAND) for i, zone in enumerate(ZONES)}
LIMITS["PM"] = (9 * BAND, HALF_LENGTH)

# combined hardening of R4 parent metal, Zarandi and Skallerud (2020). The stresses are scaled with the hardness
HARDNESS = {"WM": 303, "HAZ1": 420, "HAZ2": 385, "HAZ3": 350, "HAZ4": 320, "TZ1": 315, "TZ2": 312, "TZ3": 308,
            "TZ4": 305, "PM": 303}
E, NU, YIELD_0, C_KIN, GAMMA, Q_INF, B_ISO = 207000.0, 0.30, 546.0, 536565.0, 1500.0, -227.0, 3.1

STRESS_RATIO, CYCLES = 0.5, 15
TOL = 1e-6

model = mdb.models["Model-1"]


def box(x0, x1, y0, y1, z=1e-3):
    return dict(xMin=x0, xMax=x1, yMin=y0, yMax=y1, zMin=-z, zMax=z)


# section with the groove
sketch = model.ConstrainedSketch(name="section", sheetSize=200.0)
sketch.rectangle(point1=(0.0, 0.0), point2=(RADIUS, HALF_LENGTH))
part = model.Part(name="WELD_BAR", dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
part.BaseShell(sketch=sketch)

up_edge = part.edges.getByBoundingBox(**box(-0.1, 0.1, -0.1, HALF_LENGTH + 0.1, 0.1))[0]
placement = part.MakeSketchTransform(sketchPlane=part.faces[0], sketchUpEdge=up_edge, sketchPlaneSide=SIDE1,
                                     origin=(0.0, 0.0, 0.0))
groove = model.ConstrainedSketch(name="groove", sheetSize=200.0, gridSpacing=0.1, transform=placement)
groove.CircleByCenterPerimeter(center=(RADIUS, 0.0), point1=(RADIUS + NOTCH, 0.0))
up_edge = part.edges.getByBoundingBox(**box(-0.1, 0.1, -0.1, HALF_LENGTH + 0.1, 0.1))[0]
part.CutExtrude(sketchPlane=part.faces[0], sketchUpEdge=up_edge, sketchPlaneSide=SIDE1, sketchOrientation=RIGHT,
                sketch=groove, depth=1.0, flipExtrudeDirection=OFF)

for zone in ZONES[1:]:
    plane = part.DatumPlaneByPrincipalPlane(principalPlane=XZPLANE, offset=LIMITS[zone][0])
    part.PartitionFaceByDatumPlane(datumPlane=part.datums[plane.id], faces=part.faces)

# materials and sections
for zone in ZONES:
    scale = HARDNESS[zone] / float(HARDNESS["PM"])
    material = model.Material(name="MAT_" + zone)
    material.Elastic(table=((E, NU),))
    material.Plastic(hardening=COMBINED, dataType=PARAMETERS, numBackstresses=1,
                     table=((YIELD_0 * scale, C_KIN * scale, GAMMA, Q_INF * scale, B_ISO),))
    model.HomogeneousSolidSection(name="SEC_" + zone, material="MAT_" + zone, thickness=None)
    low, high = LIMITS[zone]
    faces = part.faces.getByBoundingBox(**box(-0.1, RADIUS + 0.1, low - TOL, high + TOL))
    part.SectionAssignment(region=regionToolset.Region(faces=faces), sectionName="SEC_" + zone, offset=0.0,
                           offsetType=MIDDLE_SURFACE, offsetField="", thicknessAssignment=FROM_SECTION)

# columns for the mesh, finest at the groove
X1, X2, X3 = 15.0, RADIUS - 2 * NOTCH, RADIUS - NOTCH
for offset in (X1, X2, X3):
    plane = part.DatumPlaneByPrincipalPlane(principalPlane=YZPLANE, offset=offset)
    part.PartitionFaceByDatumPlane(datumPlane=part.datums[plane.id], faces=part.faces[:])


def seed_graded(region, smallest, largest, horizontal):
    """Graded seeds. The small elements are at the groove (horizontal edges) or at the weld plane (vertical edges)."""
    first, second = [], []
    for edge in part.edges.getByBoundingBox(**region):
        ends = [part.vertices[i].pointOn[0] for i in edge.getVertices()]
        dx, dy = ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]
        if horizontal and abs(dx) >= abs(dy):
            (first if dx <= 0 else second).append(edge)
        elif not horizontal and abs(dy) >= abs(dx):
            (first if dy >= 0 else second).append(edge)
    sizes = dict(minSize=smallest * SIZE_FACTOR, maxSize=largest * SIZE_FACTOR, constraint=FINER)
    if first:
        part.seedEdgeByBias(biasMethod=SINGLE, end1Edges=first, **sizes)
    if second:
        part.seedEdgeByBias(biasMethod=SINGLE, end2Edges=second, **sizes)


TOP = HALF_LENGTH + 0.1
ABOVE_ZONES = 9 * BAND - 0.01
part.seedPart(size=2.0 * SIZE_FACTOR, deviationFactor=0.1, minSizeFactor=0.1)
seed_graded(box(-0.1, X1 + 0.01, -0.1, TOP), 1.0, 2.0, True)
seed_graded(box(X1 - 0.01, X2 + 0.01, -0.1, TOP), 0.5, 1.0, True)
seed_graded(box(X2 - 0.01, X3 + 0.01, -0.1, TOP), 0.2, 0.5, True)
seed_graded(box(-0.01, 0.01, ABOVE_ZONES, TOP), 0.5, 2.0, False)
seed_graded(box(X1 - 0.01, X1 + 0.01, ABOVE_ZONES, TOP), 0.5, 1.0, False)
seed_graded(box(X2 - 0.01, X2 + 0.01, ABOVE_ZONES, TOP), 0.2, 0.5, False)
seed_graded(box(X3 - 0.01, X3 + 0.01, NOTCH - 0.01, TOP), 0.2, 0.5, False)
seed_graded(box(RADIUS - 0.01, RADIUS + 0.01, NOTCH - 0.01, TOP), 0.5, 2.0, False)

above_groove = part.edges.getByBoundingBox(**box(X3 - 0.01, RADIUS + 0.1, NOTCH + 0.01, TOP))
part.seedEdgeBySize(edges=above_groove, size=0.5 * SIZE_FACTOR, constraint=FINER)
at_groove = part.edges.getByBoundingBox(**box(X3 - 0.01, RADIUS + 0.1, -0.1, NOTCH + 0.01))
part.seedEdgeBySize(edges=at_groove, size=0.2 * SIZE_FACTOR, constraint=FINER)
part.seedEdgeBySize(edges=at_groove, size=0.2 * SIZE_FACTOR, deviationFactor=0.01 * max(SIZE_FACTOR, 1.0) ** 2,
                    constraint=FINER)

element = abaqus_mesh.ElemType(elemCode=CPE8, elemLibrary=STANDARD, secondOrderAccuracy=OFF, hourglassControl=DEFAULT)
part.setElementType(regions=(part.faces[:],), elemTypes=(element,))
part.generateMesh()
print("%d nodes, %d elements" % (len(part.nodes), len(part.elements)))

# assembly, sets and load surface
assembly = model.rootAssembly
assembly.DatumCsysByDefault(CARTESIAN)
instance = assembly.Instance(name="WELD_BAR-1", part=part, dependent=ON)
assembly.Set(name="SYM_BOTTOM", nodes=instance.nodes.getByBoundingBox(**box(-0.1, RADIUS + 0.1, -1e-4, 1e-4)))
assembly.Set(name="AXIS", nodes=instance.nodes.getByBoundingBox(**box(-1e-4, 1e-4, -0.1, TOP)))
top_edges = instance.edges.getByBoundingBox(**box(-0.1, RADIUS + 0.1, HALF_LENGTH - 1e-2, HALF_LENGTH + 1e-2))
assembly.Surface(name="LOAD_FACE", side1Edges=top_edges)
for zone in ZONES:
    low, high = LIMITS[zone]
    members = instance.elements.getByBoundingBox(**box(-0.1, RADIUS + 0.1, low - TOL, high + TOL))
    assembly.Set(name="ZONE_" + zone, elements=members)

# steps, boundary conditions and load
steps = ["RAMP"]
model.StaticStep(name="RAMP", previous="Initial", timePeriod=1.0, nlgeom=ON, maxNumInc=200, initialInc=0.2,
                 minInc=1e-5, maxInc=0.2)
for cycle in range(1, CYCLES + 1):
    for direction in ("UP", "DOWN"):
        name = "CYCLE%d_%s" % (cycle, direction)
        model.StaticStep(name=name, previous=steps[-1], timePeriod=1.0, nlgeom=ON, maxNumInc=200, initialInc=0.02,
                         minInc=1e-5, maxInc=0.1)
        steps.append(name)

model.DisplacementBC(name="WELD_PLANE", createStepName="RAMP", region=assembly.sets["SYM_BOTTOM"], u1=UNSET, u2=0.0,
                     amplitude=UNSET, fixed=OFF, distributionType=UNIFORM)
model.DisplacementBC(name="BAR_AXIS", createStepName="RAMP", region=assembly.sets["AXIS"], u1=0.0, u2=UNSET,
                     amplitude=UNSET, fixed=OFF, distributionType=UNIFORM)
model.Pressure(name="LOAD", createStepName="RAMP", region=assembly.surfaces["LOAD_FACE"], distributionType=UNIFORM,
               magnitude=1.0)
for name in steps:
    fraction = 0.75 if name == "RAMP" else 1.0 if name.endswith("UP") else STRESS_RATIO
    model.loads["LOAD"].setValuesInStep(stepName=name, magnitude=-fraction * MAX_STRESS)

# all increments are needed for the stress-strain loops of the base mesh only
request = model.fieldOutputRequests["F-Output-1"]
frequency = 1 if MESH == "base" else LAST_INCREMENT
for name in steps:
    request.setValuesInStep(stepName=name, variables=("S", "LE", "PE", "PEEQ", "U", "RF"), frequency=frequency)

job = mdb.Job(name=JOB, model="Model-1", type=ANALYSIS, nodalOutputPrecision=SINGLE, resultsFormat=ODB, numCpus=1)
job.submit(consistencyChecking=OFF)
job.waitForCompletion()
print("finished: %s.odb" % JOB)
