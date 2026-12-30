"""Great Zimbabwe · the Parallel Passage and the court of the Conical Tower.

Interpretive Shona dry-stone precinct, not a survey. Metres, Y up. A station
is a half stone along an asymmetric oval. The wall toes, passage and screens
are offsets on its normals, not smaller concentric ellipses. Even the long
stretchers retain the intermediate station, so that changing the bond does
not change the bed. The daga courts are open remains, without conjectural roofs.
"""
from functools import cache
from itertools import pairwise
from math import atan2, cos, hypot, pi, sin, tau
import sys

import numpy as np
import trimesh

from .compiler import compile_document
from .historic import Composer, Form
from .schema import ArchitectInfo, BuildRequest

PRODUCT = "great-zimbabwe-conical"
ARCHITECT = ArchitectInfo(PRODUCT, "1.0.0", "Great Zimbabwe · Parallel Passage")
FORMS = {PRODUCT: Form(PRODUCT, ARCHITECT.title, (96, 13, 80), ("great-enclosure",),
                       frozenset({"batter", "tie", "chevron", "parallel", "cone", "kernel"}))}
KINDS = {
    "earth": "slab", "path": "slab", "step": "circulation", "batter": "wall",
    "lining": "wall", "packing": "core", "tie": "wall", "return": "wall",
    "parallel": "wall", "screen": "wall", "fillet": "wall", "chevron": "ornament",
    "upright": "ornament", "cone": "wall", "kernel": "core", "skirt": "wall",
    "floor": "slab", "daga": "wall", "bench": "slab", "hearth": "slab",
}
DEFAULT_SUBSTANCE = "granite"
SUBSTANCES = dict.fromkeys(("earth", "path", "floor", "bench"), "earth-fill")
SUBSTANCES["daga"] = "mud-brick"
GRADE, BED = .34, .34
N = 432
GATES = (0, 216, 315)
PASSAGE = (8, 127)
LANE = 5.56
STEPS = (0, .8, 1.6, 3.2, 4., 4.8)
# Station, setback, foot radius, number of rings, half-stones per ring.
TOWERS = ((143, 10.25, 2.8, 35, 48), (159, 9.8, 1.35, 16, 24))
COURTS = ((-16, 3, 5.8), (-8, -12, 4.4), (7, -13, 5.2), (21, -2, 5.4),
          (-8, 12, 4.6), (7, 10, 4.3), (-21, -9, 3.8))


@cache
def frame(i):
    t = tau * (i-72) / N
    dx, dz = -44*sin(t) + 4*cos(2*t), 36*cos(t)
    length = hypot(dx, dz)
    return 44*cos(t) + 2*sin(2*t), 36*sin(t), dz/length, -dx/length


def plan(i, inset):
    x, z, nx, nz = frame(i)
    return x-inset*nx, z-inset*nz


def point(i, inset, y):
    x, z = plan(i, inset)
    return x, y, z


def circle(center, angle, r, y):
    return center[0]+r*cos(angle), y, center[1]+r*sin(angle)


def bond(a, b, j, width=2):
    first = width - (j%2)*(width//2)
    yield from pairwise([a, *range(a+first, b, width), b])


def strip(sections):
    """Join successive (outer foot, inner foot, outer head, inner head) sections."""
    vertices = [p for section in sections for p in section]
    faces = [(0, 1, 3), (0, 3, 2)]
    end = len(vertices)-4
    for k in range(0, end, 4):
        for a, b, c, d in ((0,4,5,1), (2,3,7,6), (0,2,6,4), (1,5,7,3)):
            faces.extend(((k+a,k+b,k+c), (k+a,k+c,k+d)))
    faces.extend(((end,end+3,end+1), (end,end+2,end+3)))
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def fan(center, rim, closed=True):
    """Filled disk or part-disk. Share the rim tessellation of the facing stones."""
    rim = list(rim)
    vertices = [(center[0], y, center[1]) for _, y, _ in rim[0]]
    vertices.extend(p for pair in rim for p in pair)
    faces = []
    last = len(vertices)-2
    for a in range(2, last+2 if closed else last, 2):
        b = a+2 if a < last else 2
        faces.extend(((0,a,b), (1,b+1,a+1), (a,a+1,b+1), (a,b+1,b)))
    if not closed:
        faces.extend(((2,0,1), (2,1,3), (last,1,0), (last,last+1,1)))
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def arc(center, angles, low, high, foot, head=None):
    return strip([circle(center, angle, r, y)
                  for y, radii in ((low, foot), (high, head or foot)) for r in radii]
                 for angle in angles)


class Precinct(Composer):
    module = sys.modules[__name__]
    PALETTE = {
        "wall": (178, 155, 125, 255), "lining": (165, 146, 126, 255),
        "core": (131, 103, 79, 255), "tie": (166, 139, 107, 255),
        "return": (193, 162, 119, 255), "parallel": (166, 153, 137, 255),
        "earth": (164, 90, 56, 255), "path": (211, 140, 87, 255),
        "step": (211, 181, 138, 255), "fillet": (107, 79, 64, 255),
        "chevron": (245, 207, 141, 255), "upright": (111, 99, 89, 255),
        "cone": (209, 166, 111, 255), "floor": (216, 137, 75, 255),
        "daga": (188, 78, 45, 255), "bench": (241, 166, 94, 255), "hearth": (83, 64, 56, 255),
    }

    def place(self, role, mesh, **tags):
        self.mesh(role, mesh, **tags)
        # Vary whole stones, not individual triangles.
        if "unit" in tags:
            p = self.placements[-1]
            shade = self.rng.randrange(-19, 16)
            p.material = (*[min(255, c+shade) for c in p.material[:3]], 255)

    def compose(self):
        Masonry(self.place).assemble()
        return self.document({"gates": GATES, "passage": PASSAGE, "tower_rings": [t[3] for t in TOWERS]})


class Masonry:
    """Stream world-space members to the compiler or directly to a geometric survey."""
    def __init__(self, emit):
        self.mesh = emit

    def lay(self, role, mesh, **tags):
        unit = "core" if KINDS[role] == "core" else "radial_ashlar"
        self.mesh(role, mesh, unit=unit, **tags)

    def ground(self):
        self.mesh("earth", fan((0, 0), [(point(i, 6.32, 0), point(i, 6.32, GRADE))
                                       for i in range(N)]))
        for a in range(0, N, 12):
            for outer, inner in ((-3.6, 4.8), (4.8, 6.32)):
                self.mesh("path" if inner == 6.32 else "earth",
                          strip([point(i, d, y) for y in (0, GRADE) for d in (outer, inner)]
                                for i in range(a, a+13)))
        for gate in GATES:
            for j, (outer, inner) in enumerate(pairwise(STEPS)):
                h = GRADE + .16*(3-abs(2-j))
                edges = (outer, 2.4, inner) if j == 2 else (outer, inner)
                for pair in pairwise(edges):
                    for a, b in bond(gate-2, gate+2, j):
                        self.lay("step", strip([point(i, d, y) for y in (GRADE, h) for d in pair]
                                               for i in range(a, b+1)), gate=gate, step=j)

    def nose(self, station, sign, j, depth, radius, lean, core=0):
        """Round back onto the lining, tangent to the run at both arrises."""
        _, _, nx, nz = frame(station)
        angle = atan2(nz, nx) + (pi if sign < 0 else 0)
        center = plan(station, depth)
        y = GRADE + BED*j
        angles = [angle+pi*i/16 for i in range(17)]
        r = radius - j*lean
        if core:
            for a, b in bond(0, 16, j):
                self.lay("return", arc(center, angles[a:b+1], y, y+BED, (r, core), (r-lean, core)),
                         station=station, course=j)
        rim = [(circle(center, t, core or r, y), circle(center, t, core or r-lean, y+BED))
               for t in angles]
        for part in ([rim[:9], rim[8:]] if not core and r > .8 else [rim]):
            self.lay("packing" if core else "return", fan(center, part, closed=False),
                     station=station, course=j)

    def frieze(self, j, back):
        """Two rising and falling bands. Fitted spandrels, not a decal on the batter."""
        for a in range(68, 168):
            def profile(i, top):
                start = .055 if i%2 == 0 else .405
                rise = (0., start, start+.22, 2*BED)[top]
                y = GRADE + j*BED + rise
                d = .032*(j + rise/BED) - (.085 if top in (1, 2) else 0)
                return point(i, d, y), point(i, back, y)

            for k, role in enumerate(("fillet", "chevron", "fillet")):
                self.lay(role, strip(profile(i, k) + profile(i, k+1)
                                     for i in (a, a+1)), station=a, course=j)

    def enceinte(self, start, end, height, left, right):
        for j in range(height):
            # Both ends fall away in steps; only the low courses reach the round jambs.
            a = start + 4*max(0, j+1-left)
            b = end - 4*max(0, j+1-right)
            y = GRADE + BED*j
            front = .032*j
            back = .74 + .16*(j//5)
            for i, direction in ((start, -1), (end, 1)):
                if i in (a, b):
                    self.nose(i, direction, j, 2.4, 2.4, .032, 2.4-back)

            def lay_run(role, lo, hi, depths, pitch=2):
                for u, v in bond(lo, hi, j, pitch):
                    self.lay(role, strip([point(i, d, y+h) for h, pair in zip((0, BED), depths)
                                          for d in pair] for i in range(u, v+1)),
                             course=j, station=u)

            if j in (4, 10, 16, 22, 31):
                # Turn the blocks across the beds. Three or four narrow headers
                # break both face/core seams; at the crest a pair spans the wall.
                count = 4 if j < 16 else (3 if j < 31 else 2)
                cuts = [front+k*(4.8-2*front)/count for k in range(1, count)]
                bottom = [front, *cuts, 4.8-front]
                top = [front+.032, *cuts, 4.8-front-.032]
                for beds in zip(pairwise(bottom), pairwise(top)):
                    lay_run("tie", a, b, beds, 1)
                continue
            lay_run("packing", a, b, [(back, 4.8-back)]*2, 4)
            lay_run("lining", a, b, [(4.8-back, 4.8-front), (4.8-back, 4.8-front-.032)])
            skin = [(front, back), (front+.032, back)]
            if 26 <= j < 30:
                lay_run("batter", a, 68, skin)
                lay_run("batter", 168, b, skin)
                if j%2 == 0:
                    self.frieze(j, back)
            else:
                lay_run("batter", a, b, skin)
        if height == 32:
            for i in range(70, 168, 7):
                y = GRADE + height*BED
                self.mesh("upright", strip([point(s, d, h) for h in (y, y+1.3+.2*(i%3))
                                            for d in (1.76, 2.18)] for s in (i, i+.72)),
                          station=i, construction="upright monolith")

    def partition(self, role, start, end, depth, radius, height):
        for j in range(height):
            y = GRADE + BED*j
            r = radius - .015*j
            joint = [depth + (-1)**j*.06] if role == "parallel" else []
            bottom = [depth-r, *joint, depth+r]
            top = [depth-r+.015, *joint, depth+r-.015]
            for foot, head in zip(pairwise(bottom), pairwise(top)):
                for a, b in bond(start, end, j):
                    self.lay(role, strip([point(i, d, h) for h, pair in ((y, foot), (y+BED, head))
                                          for d in pair] for i in range(a, b+1)), station=a, course=j)
            self.nose(start, -1, j, depth, radius, .015)
            self.nose(end, 1, j, depth, radius, .015)

    def tower(self, station, depth, radius, courses, n):
        center = plan(station, depth)

        def section(u):
            r = radius*(1-.33*u-.33*u*u)
            return r, r-radius*(.29-.15*u)

        for j in range(courses):
            y = GRADE + .3*j
            foot, head = section(j/courses), section((j+1)/courses)
            angles = [tau*i/n for i in range(n)]
            rim = [(circle(center, t, foot[1], y), circle(center, t, head[1], y+.3)) for t in angles]
            self.lay("kernel", fan(center, rim), course=j, tower=station)
            for i in range(j%2, n, 2):
                self.lay("cone", arc(center, [angles[k%n] for k in (i, i+1, i+2)], y, y+.3, foot, head),
                         course=j, tower=station)

    def court(self, x, z, radius):
        center = x, z
        # Open the doorway towards the plaza and return the seat on the far side.
        angles = [atan2(-z, -x) + tau*i/48 for i in range(49)]
        y = GRADE+.18
        self.mesh("floor", fan(center, [(circle(center, t, radius-.5, GRADE),
                                         circle(center, t, radius-.5, y)) for t in angles[:-1]]))
        for i in range(0, 48, 2):
            self.lay("skirt", arc(center, angles[i:i+3], GRADE, y, (radius, radius-.5)))
        for j in range(5):
            margin = 2 + max(0, j-1)*3
            for a, b in bond(margin, 48-margin, j):
                self.mesh("daga", arc(center, angles[a:b+1], y+.36*j, y+.36*(j+1),
                                      (radius-.04*j, radius-.5), (radius-.04*(j+1), radius-.5)))
        for i in range(12, 36, 2):
            self.mesh("bench", arc(center, angles[i:i+3], y, y+.4, (radius-.5, radius-1.12)))
        for i in range(0, 48, 4):
            self.lay("hearth", arc(center, angles[i:i+5], y, y+.16, (.84, .57)))

    def assemble(self):
        self.ground()
        self.enceinte(7, 209, 32, 18, 22)
        self.enceinte(223, 308, 20, 18, 13)
        self.enceinte(322, 425, 17, 12, 15)
        self.partition("parallel", *PASSAGE, 7.37, 1.05, 21)
        for a, b, d, h in ((102,165,16.4,11), (174,211,16.4,10),
                           (227,301,11.8,9), (330,410,12.4,8)):
            self.partition("screen", a, b, d, .65, h)
        for tower in TOWERS:
            self.tower(*tower)
        for court in COURTS:
            self.court(*court)


def route():
    """Paving and overhead samples at the saddles, along the slot and around the tower."""
    for gate in GATES:
        for i in (gate-1, gate, gate+1):
            for d in (-2.8, -2, -1.2, -.4, 5.16, LANE):
                yield *plan(i, d), GRADE
            for j, (a, b) in enumerate(pairwise(STEPS)):
                for u in (.25, .75):
                    yield *plan(i, a+(b-a)*u), GRADE+.16*(3-abs(2-j))
    for i in range(217):
        for d in (LANE-.52, LANE, LANE+.52):
            yield *plan(i, d), GRADE
    x, z = plan(*TOWERS[0][:2])
    for i in range(96):
        yield x+4.69*cos(tau*i/96), z+4.69*sin(tau*i/96), GRADE
    for x, z, radius in COURTS:
        r = hypot(x, z)
        for i in range(15):
            d = 1.2 + (radius-1.4)*i/14
            yield x*(1-d/r), z*(1-d/r), GRADE+.18


def soundings(tri, station, levels):
    """Dry joints on horizontal rays fired inwards through the two walls.

    Return *both* crossings of every stone: an unfilled joint separates its
    neighbours' exit and entry. Probe between stations and away from bed joints.
    """
    x, z, nx, nz = frame(station)
    dx, dz = tri[:, :, 0]-x, tri[:, :, 2]-z
    side = nx*dz - nz*dx
    cut = (side.min(1) <= 0) & (side.max(1) >= 0)
    faces = np.stack((side[cut], tri[cut, :, 1], -nx*dx[cut]-nz*dz[cut]), axis=2)
    a, b, c = faces.transpose(1, 2, 0)
    b, c = b-a, c-a
    det = b[0]*c[1] - c[0]*b[1]
    det[abs(det) < 1e-10] = np.nan
    for y in levels:
        u = (-a[0]*c[1] - (y-a[1])*c[0])/det
        v = (b[0]*(y-a[1]) + b[1]*a[0])/det
        depth = a[2]+u*b[2]+v*c[2]
        hit = (u >= 0) & (v >= 0) & (u+v <= 1) & (depth > -.1) & (depth < 9)
        yield np.sort(depth[hit])


def build():
    request = BuildRequest(architect=PRODUCT, product=PRODUCT, style="shona", detail="concept")
    return compile_document(Precinct(request).compose())
