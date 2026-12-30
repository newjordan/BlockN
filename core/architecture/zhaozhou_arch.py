"""Zhaozhou / Anji Bridge, Hebei · Sui open-spandrel construction study.

Metres, Y up, X along the road, Z downstream. Scale after ASCE, Historic
Landmarks, 'Zhaozhou Bridge' (122.6 ft span, 23.9 ft rise, 167 ft length,
28 limestone ribs, iron dovetails). Not a restitution: the taper, coursing,
soffit key pattern, flood barrels, approaches and carvings are interpretations.
Each bank is built from the crown out. The inclined spring bed is the very
same radius as the last joint of the fan, not a square pier under its toe.
"""
from itertools import pairwise, product
from math import asin, cos, pi, sin
import sys

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .compiler import compile_document
from .historic import Composer, Form, _bond
from .masonry import _clip_horizontal_band, _clip_vertical_band
from .schema import ArchitectInfo, BuildRequest

PRODUCT = "zhaozhou-arch"
ARCHITECT = ArchitectInfo(PRODUCT, "1.0.0", "Zhaozhou · Anji Bridge")
FORMS = {PRODUCT: Form(PRODUCT, ARCHITECT.title, (50.9, 12, 10), ("xiao-river",),
                       frozenset({"rib", "key", "backing", "skewback", "flood", "road", "rail"}))}
KINDS = {
    "footing": "foundation", "skewback": "foundation", "rib": "arch", "key": "tie",
    "backing": "arch", "spandrel": "wall", "flood": "arch", "road": "slab", "track": "slab",
    "walk": "circulation", "curb": "slab", "panel": "wall", "rail": "lintel", "post": "column",
    "collar": "ornament", "bud": "ornament", "cloud": "ornament", "pearl": "ornament",
    "mask": "ornament", "brow": "ornament", "eye": "ornament",
}
DEFAULT_SUBSTANCE = "limestone"
SUBSTANCES = {"key": "wrought-iron", "track": "granite", "footing": "granite", "eye": "basalt"}
END, SPRING, SPAN, RISE = 25.45, 1.6, 37.37, 7.29
RADIUS = ((SPAN/2)**2 + RISE**2)/(2*RISE)
ANGLE = asin(SPAN/(2*RADIUS))
RIBS, STONES = 28, 30  # across, and along *each half* of a rib
RING, BACK = 1.02, 1.20
# Centre station, spring above the main spring, clear radius, ring depth, divisions.
EYES = ((15.15, 5.50, 1.50, .36, 16), (20.75, 3.91, 2.05, .45, 20))
BAY = END/16
KNOTS = [i*BAY for i in range(17)]
GRADES = [SPRING + 8.78 - .108*BAY*(i*i/8 if i < 4 else i-2) for i in range(17)]
PAVING = .28


def deck(x):
    """Bed under the paving; straight ramps easing into four chords at the crown."""
    return float(np.interp(abs(x), KNOTS, GRADES))


def breadth(x):
    return 8.5 + .5*abs(x)/END


def arc(i, depth=0.):
    a = ANGLE*i/STONES
    return (RADIUS+depth)*sin(a), SPRING+RISE-RADIUS+(RADIUS+depth)*cos(a)


def eye_arc(eye, depth=0.):
    x, y, r, _, n = eye
    return [(x-(r+depth)*cos(pi*i/n), SPRING+y+(r+depth)*sin(pi*i/n)) for i in range(n+1)]


def segment(profile, a, b):
    """Retain every intermediate chord when cutting a seat or a bed."""
    xs, ys = zip(*profile)
    return [(a, float(np.interp(a, xs, ys))), *((x, y) for x, y in profile if a+1e-9 < x < b-1e-9),
            (b, float(np.interp(b, xs, ys)))]


# A positive XY quadrilateral, swept towards +Z. Opposite sides use the
# same diagonal so even warped key flanks meet on both triangles.
QUADS = ((0,3,2,1), (4,5,6,7), (0,1,5,4), (3,7,6,2), (0,4,7,3), (1,2,6,5))
BOX = [(a, b, c) for i, j, k, l in QUADS for a, b, c in ((i, j, k), (i, k, l))]


def dovetail(i, joint, part):
    """Recessed iron across two ribs. part=-1/+1 cuts the respective stones.

    The grid is local to a voussoir: chord, depth, rib number. Remove the
    two half sockets from the stone and give those very cells to the iron.
    Cancel shared quads *within* each member before triangulating its skin.
    """
    rows = [(-1, .16), (-.4, .16), (0, .07), (.4, .16), (1, .16)]
    rim = [[arc(t, d) for t in (i, i+1)] for d in (0., .065, RING)]
    vertices, ids, skin = [], {}, {}

    def corner(u, d, v):
        name = u, d, v
        if name not in ids:
            offset, s = rows[v]
            f = (0, .5-s, .5+s, 1)[u]
            (x, y), (a, b) = rim[d]
            x, y = x+f*(a-x), y+f*(b-y)
            ids[name] = len(vertices)
            vertices.append((x, y, (joint+offset-RIBS/2)*breadth(x)/RIBS))
        return ids[name]

    for u, d, v in product(range(3), range(2), range(4)):
        socket = u == 1 and d == 0 and v in (1, 2)
        if socket != (part == 0) or (part < 0 and v >= 2) or (part > 0 and v < 2):
            continue
        cell = [corner(u+dx, d+dy, k) for k in (v, v+1) for dx, dy in ((0,0),(1,0),(1,1),(0,1))]
        for face in QUADS:
            quad = tuple(cell[p] for p in face)
            key = tuple(sorted(quad))
            if key in skin:
                del skin[key]
            else:
                skin[key] = quad
    faces = [t for a, b, c, d in skin.values() for t in ((a,b,c), (a,c,d))]
    return vertices, faces


class Bridge:
    """Stream complete world-space members for the compiler or a fast survey."""
    def __init__(self, emit):
        self.emit = emit

    def pair(self, role, vertices, faces, **tags):
        # Reflect in X, reversing winding, but not the upstream/downstream order.
        vertices = np.asarray(vertices, float)
        faces = np.asarray(faces)
        for bank in (-1, 1):
            mesh = trimesh.Trimesh(vertices*[bank, 1, 1], faces[:, ::bank], process=False)
            self.emit(role, mesh, bank=bank, **tags)

    def course(self, role, polygon, spans, **tags):
        """Extrude an elevation in fractional rib coordinates, with the plan taper."""
        if len(polygon) == 4:
            xy, faces = np.asarray(polygon), BOX
        else:
            template = extrude_profile(polygon, 1)
            xy, faces = template.vertices[:len(template.vertices)//2, :2], template.faces
        unit = breadth(xy[:, 0])/RIBS
        for a, b in spans:
            z = np.concatenate([(k-RIBS/2)*unit for k in (a, b)])
            self.pair(role, np.column_stack((np.tile(xy, (2, 1)), z)), faces, strip=a, **tags)

    def fan(self):
        for i in range(STONES):
            joints = range(1+(i//4)%2, RIBS, 2) if i%4 == 1 else ()
            plain = set(range(RIBS))
            for joint in joints:
                for part in (-1, 1):
                    rib = joint-1 if part < 0 else joint
                    plain.remove(rib)
                    self.pair("rib", *dovetail(i, joint, part), strip=rib, stone=i)
                self.pair("key", *dovetail(i, joint, 0), joint=joint, stone=i)
            self.course("rib", [arc(i), arc(i+1), arc(i+1, RING), arc(i, RING)],
                        [(j,j+1) for j in sorted(plain)], stone=i)
            self.course("backing", [arc(i, RING), arc(i+1, RING), arc(i+1, BACK), arc(i, BACK)],
                        _bond(0, RIBS, 8, i%2), stone=i)

    def abutments(self):
        toe, heel = arc(STONES), arc(STONES, BACK)
        for j in range(4):
            a = toe[0] - .22*(3-j)
            y = SPRING*j/4
            for x, b in _bond(a, END, 6, j%2):
                self.course("footing", [(x,y), (b,y), (b,y+.4), (x,y+.4)],
                            _bond(j-3, RIBS+3-j, 10, j%2), course=j)
        for j in range(2):
            a, b = (arc(STONES, BACK*k/2) for k in (j, j+1))
            for l, r in _bond(b[0], END, 5, j%2):
                self.course("skewback", [(a[0] if l == b[0] else l, a[1]), (r,a[1]), (r,b[1]), (l,b[1])],
                            _bond(0, RIBS, 9, j%2), course=j)
        return [arc(i, BACK) for i in range(STONES+1)] + [(END, heel[1])]

    def shoulders(self, sill):
        # The three wall profiles meet over the crowns, not across the lights.
        # At each jamb a level ledge the depth of the ring receives the spring.
        left, right = [], []
        for n, eye in enumerate(EYES):
            low, high = eye_arc(eye), eye_arc(eye, eye[3])
            for i in range(eye[4]):
                self.course("flood", [low[i], low[i+1], high[i+1], high[i]],
                            _bond(0, RIBS, 14, i%2), eye=n, stone=i)
            mid = eye[4]//2
            left.append([low[0], *high[:mid+1]])
            right.append([*high[mid:], low[-1]])
        roof = list(zip(KNOTS, GRADES))
        for start, stop in zip([[], *right], [*left, []]):
            floor = segment(sill, start[-1][0] if start else 0, stop[0][0] if stop else END)
            top = segment(roof, start[0][0] if start else 0, stop[-1][0] if stop else END)
            profile = start + floor + stop + top[::-1]
            for j in range(19):
                y = sill[-1][1]+j*.43
                band = _clip_horizontal_band(profile, y, y+.43)
                if not band:
                    continue
                xs = [p[0] for p in band]
                a, b = min(xs), max(xs)
                for l, r in _bond(a, b, max(1, round((b-a)/1.12)), j%2):
                    stone = _clip_vertical_band(band, l, r)
                    self.course("spandrel", stone, _bond(0, RIBS, 10, j%2), course=j)

    def pavement(self):
        edges = (0, 1.2, 2.7, 3.6, 5.1, 6.7, 8, 9.65, 11.3, 12.8, 14.35)
        for j, (l, r) in enumerate(pairwise(edges)):
            role = "curb" if l == 12.8 else "walk" if l >= 8 else "track" if l == 2.7 else "road"
            for a, b in _bond(0, END, 32 if l < 8 else 24, j%2):
                bottom = segment(list(zip(KNOTS, GRADES)), a, b)
                head = [(x, y+PAVING+(.13 if role == 'curb' else 0)) for x, y in bottom]
                self.course(role, bottom+head[::-1], [(14-r,14-l), (14+l,14+r)])

    def relief(self, role, profile, z0, z1, **tags):
        """Carve both edges at offsets from the sloping sides, measured in metres."""
        mesh = extrude_profile(profile, z1-z0)
        v = mesh.vertices.copy()
        v[:, 2] += breadth(v[:, 0])/2+(z0+z1)/2
        for side in (-1, 1):
            self.pair(role, v*[1,1,side], mesh.faces[:, ::side], side=side, **tags)

    def parapets(self):
        # A sinuous pair of cloud tails flanks the pearl on both faces of every panel.
        tail = [(0,.04), (.14,.14), (.30,.09), (.37,.02), (.48,.06), (.48,.14),
                (.55,.08), (.54,-.04), (.42,-.10), (.29,-.05), (.20,.04), (.12,.03),
                (.15,-.06), (.24,-.09), (.22,-.15), (.06,-.13), (0,-.04)]
        for i, (a, b) in enumerate(pairwise(KNOTS)):
            mid = (a+b)/2
            base = deck(mid)+PAVING+.13
            pitch = (deck(b)-deck(a))/BAY

            def panel(shape):
                return [(mid+x, base+h+pitch*x) for x, h in shape]

            s = BAY/2-.13
            for role, y, h, w in (("collar",0,.11,.14), ("panel",.11,.64,.074),
                                  ("collar",.64,.70,.12), ("rail",.82,.98,.118)):
                self.relief(role, panel([(-s,y),(s,y),(s,h),(-s,h)]), -.14-w, -.14+w, bay=i)
            for z0, z1 in ((-.248,-.214), (-.066,-.032)):
                for hand in (-1, 1):
                    p = [(hand*(.11+x), .38+y) for x, y in tail]
                    self.relief("cloud", panel(p), z0, z1, bay=i)
                circle = [(.095*cos(k*pi/8), .38+.095*sin(k*pi/8)) for k in range(16)]
                self.relief("pearl", panel(circle), z0, z1, bay=i)
        for i, x in enumerate(KNOTS):
            a, b = max(0., x-.13), min(END, x+.13)
            base = deck(x)+PAVING+.13
            foot = [(u, h+PAVING+.13) for u, h in segment(list(zip(KNOTS, GRADES)), a, b)]
            self.relief("post", foot + [(b,base+1),(a,base+1)], -.30,.02, pier=i)
            for role, low, high, width, depth in (("collar",1.,1.08,.17,.19), ("bud",1.08,1.30,.122,.12)):
                # End and centre ornaments are half profiles.
                l, r = max(0, x-width), min(END, x+width)
                shoulder = base+high-(high-low)*.4
                profile = [(l,base+low),(r,base+low),(r,shoulder)]
                profile += [(min(r,x+.05),base+high),(max(l,x-.05),base+high),(l,shoulder)]
                self.relief(role, profile, -.14-depth, -.14+depth, pier=i)

    def water_beast(self):
        # Two projecting stone masks over the river, meeting on the crown joint.
        y = SPRING+RISE
        for role, lo, hi, outline in (
            ("mask", 0, .16, [(0,.02),(.26,.02),(.41,.36),(.33,.68),(.48,1.01),(.18,.93),(0,.86)]),
            ("brow", .16, .26, [(0,.04),(.23,.04),(.28,.17),(.21,.25),(0,.25)]),
            ("mask", .16, .40, [(0,.29),(.26,.29),(.25,.39),(.11,.49),(.08,.73),(0,.8)]),
            ("brow", .16, .28, [(.12,.69),(.30,.78),(.32,.89),(.10,.81)]),
            ("eye", .16, .22, [(.16,.56),(.22,.51),(.29,.55),(.29,.63),(.22,.66),(.16,.63)]),
            ("eye", .40, .42, [(.09,.34),(.17,.34),(.15,.40),(.09,.4)]),
        ):
            self.relief(role, [(x, y+h) for x, h in outline], lo, hi)

    def assemble(self):
        self.fan()
        self.shoulders(self.abutments())
        self.pavement()
        self.parapets()
        self.water_beast()


def route():
    for i in range(-128, 128):
        x = END*(i+.5)/128
        for strip in (-11.8, -9, -3, 0, 3, 9, 11.8):
            yield x, strip*breadth(x)/RIBS, deck(x)+PAVING


def waterways(tri, levels):
    """Clear X intervals all the way through the bridge along Z, at each Y.

    Project *every* triangle (including buried obstructions), slice in XY,
    then subtract the union, not the envelope. Sample between vertex levels.
    """
    low, high = tri[:, :, 1].min(1), tri[:, :, 1].max(1)
    for y in levels:
        t = tri[(low < y) & (high > y), :, :2]
        u = np.roll(t, 1, axis=1)
        edge = (t[:, :, 1] < y) != (u[:, :, 1] < y)
        a, b = t[edge], u[edge]
        ends = (a[:, 0]+(y-a[:, 1])*(b[:, 0]-a[:, 0])/(b[:, 1]-a[:, 1])).reshape(-1, 2)
        left, right = np.sort(ends, axis=1).T
        order = np.argsort(left)
        start = np.r_[-END, np.maximum.accumulate(right[order])]
        stop = np.r_[left[order], END]
        clear = stop-start > 1e-5
        yield np.column_stack((start[clear], stop[clear]))


def aperture_areas(tri):
    """Mid-ordinate integration of clear projected area above spring line (m²).

    Stepped at vertex levels; straight chord widths are linear between them
    in the undamaged elevation. This is open geometry, not a discharge rate.
    """
    y = tri[:, :, 1].ravel()
    levels = np.unique(np.r_[SPRING, np.round(y[(y > SPRING) & (y < SPRING+RISE)], 5), SPRING+RISE])
    areas = np.zeros(5)
    rows = waterways(tri, (levels[1:]+levels[:-1])/2)
    for dy, gaps in zip(np.diff(levels), rows):
        for a, b in gaps:
            mid = (a+b)/2
            index = 2 if a < 0 < b else 0 if mid < -18 else 1 if mid < 0 else 3 if mid < 18 else 4
            areas[index] += (b-a)*dy
    return areas


def crossings(tri, x, y):
    """Sorted Z intersections with all members on a non-grazing line."""
    a, b, c = tri.transpose(1, 2, 0)
    b, c = b-a, c-a
    det = b[0]*c[1]-b[1]*c[0]
    det[abs(det) < 1e-10] = np.nan
    u = ((x-a[0])*c[1]-(y-a[1])*c[0])/det
    v = ((y-a[1])*b[0]-(x-a[0])*b[1])/det
    z = a[2]+u*b[2]+v*c[2]
    return np.sort(z[(u >= 0) & (v >= 0) & (u+v <= 1)])


def fan_faults(tri):
    """Traverse all 28 strips above the keys, at the necks and through both wings."""
    low, high = tri[:, :, 0].min(1), tri[:, :, 0].max(1)
    for bank, i in product((-1, 1), range(STONES)):
        keys = range(1+(i//4)%2, RIBS, 2) if i%4 == 1 else ()
        for depth, f in ((.715,.483), (.031,.524), (.031,.613)):
            a, b = arc(i, depth), arc(i+1, depth)
            x = bank*(a[0]+f*(b[0]-a[0]))
            y = a[1]+f*(b[1]-a[1])
            hits = crossings(tri[(low < x) & (high > x)], x, y)*RIBS/breadth(x)+RIBS/2
            joints = [0]
            for j in range(1, RIBS):
                if j in keys and depth < .065:
                    w = .4*(f-.57)/.09
                    joints.extend([j-.4, j+.4] if f < .57 else [j-.4, j-w, j, j+w, j+.4])
                else:
                    joints.append(j)
            expected = np.repeat([*joints, RIBS], 2)[1:-1]
            # Wing flanks are two flat triangles on a taper: allow .001 of a
            # strip there, but require the two sides of each joint to coincide.
            if (hits.shape != expected.shape or np.max(abs(hits-expected)) > .001
                    or np.max(abs(hits[1:-1:2]-hits[2::2])) > .00005):
                yield bank, i, depth, f, hits


class Anji(Composer):
    module = sys.modules[__name__]
    PALETTE = {
        "foundation": (125,130,127,255), "skewback": (167,161,144,255), "rib": (199,192,165,255),
        "key": (75,55,43,255), "backing": (151,147,129,255), "spandrel": (169,165,147,255),
        "flood": (211,202,173,255), "road": (158,152,139,255), "track": (106,119,120,255),
        "walk": (183,171,149,255), "curb": (210,201,177,255), "panel": (187,185,162,255),
        "post": (217,212,194,255), "rail": (218,211,186,255), "collar": (197,188,161,255),
        "cloud": (235,222,188,255), "pearl": (223,183,119,255), "mask": (205,184,146,255),
        "eye": (67,62,63,255), "brow": (234,209,164,255),
    }

    def place(self, role, mesh, **tags):
        self.mesh(role, mesh, **tags)
        p = self.placements[-1]
        shift = self.rng.randint(-18, 14) if KINDS[role] != "ornament" else 0
        p.material = (*[c+shift for c in p.material[:3]], 255)

    def compose(self):
        Bridge(self.place).assemble()
        return self.document({"ribs": RIBS, "span": SPAN, "rise": RISE, "relief_barrels": EYES})


def build():
    request = BuildRequest(architect=PRODUCT, product=PRODUCT, style="sui", detail="concept")
    return compile_document(Anji(request).compose())
