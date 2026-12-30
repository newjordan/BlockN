"""Tustin, California · NAS Santa Ana Building 29, 1942–43. Y up, metres.

RBF Consulting, The Tustin Hangars: Titans of History (2008), pp. 21–22,
28–31, 36, 38–42, 44. https://www.tustinca.org/DocumentCenter/View/1163
51 Oregon Douglas fir arches at 20 ft, A supports, X/K bracing, grooved
ring connections, twin high walks and two six-leaf rolling ends. Follow
the parabolic description on p. 30, not a literal catenary (p. 28).

An interpretive framing model, not shop drawings. In particular the
panelisation, spliced chords, split steel inserts, rake seats, wind skin,
carriages, guide profiles and synchronous strokes are proposals. Hardware
stacks are single solids; curtain cassettes stand for many boards. No
services, foundations, drives, strength or timber movement simulation.
"""
from math import cos, pi
from typing import NamedTuple

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .canandaigua_elm import shell
from .kigumi import block
from .sannai_kuri import area, clip


FT = .3048
BAY = 20*FT
ENDS = 25*BAY
HALF = 44.52
HEEL = 6.2
RISE = 51.25-HEEL
PANELS = 20
DEPTH = 3.84
LAND = .14                       # rise of the lips above the two beds
FLANGE = .20                     # half chord depth
BACK, SEAM, FACE = -.12, .12, .226
SIDES = (-1, 1)
K_PANELS = (0, 4, 8, 11, 15, 19)
FISH_END = .84


def _unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def _stations():
    """Space almost equally by arc length. Offset *lines*, intersect at mitres."""
    u = np.linspace(-1., 1., 2001)
    arc = np.cumsum(np.hypot(HALF, 2*RISE*(u[1:]+u[:-1])/2))
    s = np.interp(np.linspace(0, arc[-1], PANELS+1), np.r_[0., arc], u)
    p = np.column_stack((HALF*s, HEEL+RISE*(1-s*s)))
    t = _unit(np.diff(p, axis=0))
    n = t[:, ::-1]*[-1., 1.]
    mitres = n[1:]+n[:-1]
    lines = np.vstack(([1/n[0, 0], 0], mitres/(mitres*n[1:]).sum(axis=1)[:, None],
                       [1/n[-1, 0], 0]))
    return p, t, n, lines


P, T, N, MITRE = _stations()
# A dodecagon with a flat across each cardinal point; distances to flats.
_ANGLE = (np.arange(12)-4.5)*pi/6
_DIE = np.column_stack((np.cos(_ANGLE), np.sin(_ANGLE)))/cos(pi/12)


def _xyz(xy, z):
    return np.column_stack((xy, np.full(len(xy), z)))


def _cap(rect, rim):
    """Triangulate a trapezium minus a punch; each corner sees three flanks."""
    for i, a in enumerate(rect):
        b = rect[(i+1)%4]
        p, q, r, s = (rim+(3*i+t)%12 for t in range(4))
        yield a, q, p
        yield a, b, r
        yield a, r, q
        yield b, s, r


def _mill(cuts, punches, plate=False):
    """One or two cells sharing a cut, no hidden face between them.

    Each cell is bored through *and* has a stopped annular groove. Preserve
    this layout through GLB: four arrises per cut then six 12-point contours
    per punch, from the back of the hole out to the lip of the groove.
    """
    lo, hi = (-FACE, -SEAM) if plate else (BACK, SEAM)
    verts = [_xyz(cut, z) for cut in cuts for z in (lo, hi)]
    faces = []

    def quad(a, b, c, d):
        faces.extend(((a, b, c), (a, c, d)))

    for i, (centre, grain) in enumerate(punches):
        rim = 4*len(cuts)+72*i
        shape = _DIE @ [grain, grain[::-1]*[-1, 1]]
        verts.extend(_xyz(centre+shape*r, z) for r, z in (
            (.0185, lo), (.0185, hi), (.044, hi), (.044, hi-.019),
            (.052, hi-.019), (.052, hi)))
        for a in range(rim+12, rim+72, 12):
            for j in range(12):
                b, c = a+j, a+(j+1)%12
                quad(b, c, c-12, b-12)
        border = 4*i+np.array([0, 4, 5, 1])
        faces.extend(_cap(border+2, rim+60))
        faces.extend((a, c, b) for a, b, c in _cap(border, rim))
        for k, (a, b) in enumerate(zip(border, np.roll(border, -1))):
            if (k == 1 and i+1 < len(punches)) or (k == 3 and i):
                continue
            quad(a, b, b+2, a+2)
    points = np.concatenate(verts)
    if plate:
        points[:, 2] *= -1
        faces = np.asarray(faces)[:, ::-1]
    return trimesh.Trimesh(points, faces, process=False)


def iron(split=.004):
    """Turned clamp stack and a genuinely open C, not a torus on the face."""
    if not .001 <= split <= .012:
        raise ValueError('ring split')

    def arc(r):
        return np.vstack(([r, split/2], np.roll(_DIE, -5, axis=0)*r, [r, -split/2]))

    core, rim = arc(.045), arc(.051)
    ring = shell(np.stack([_xyz(a, SEAM+z) for a, z in (
        (core, -.018), (core, .018), (rim, .018), (rim, -.018))], axis=1))
    bolt = shell([_xyz(_DIE*r, z) for r, z in (
        (.061, BACK-.024), (.061, BACK), (.016, BACK), (.016, FACE),
        (.053, FACE), (.053, FACE+.032))])
    return ring, bolt


def moved(m, dx=0., dy=0., dz=0.):
    # Every emitted instance must survive independent translation by the exporter.
    return trimesh.Trimesh(m.vertices+[dx, dy, dz], m.faces.copy(), process=False)


def stringer(depth):
    """Run both punches of a fish across the butt, one in each grain frame."""
    nodes = P+depth*MITRE
    cuts = nodes[:, None]+np.array([[-FLANGE], [FLANGE]])*MITRE[:, None]
    for i, t in enumerate(T):
        a, b = nodes[i], nodes[i+1]
        ends, holes = [cuts[i]], []
        if i:
            holes.append((a+.46*t, t))
        if 0 < i < PANELS-1:
            ends.append((a+b)/2+np.array([[-FLANGE], [FLANGE]])*N[i])
        if i < PANELS-1:
            holes.append((b-.46*t, t))
        yield 'chord', _mill([*ends, cuts[i+1]], holes)

    ring, bolt = iron()
    for i in range(1, PANELS):
        ends, holes = [], []
        for s, j in ((-1, i-1), (1, i)):
            ends.append(nodes[i]+s*FISH_END*T[j]+np.array([[-FLANGE], [FLANGE]])*N[j])
            holes.append((nodes[i]+s*.46*T[j], T[j]))
        yield 'fish', _mill([ends[0], cuts[i], ends[1]], holes, plate=True)
        for centre, t in holes:
            for role, m in (('ring', ring), ('bolt', bolt)):
                xy = m.vertices[:, :2] @ [t, t[::-1]*[-1, 1]] + centre
                yield role, trimesh.Trimesh(np.column_stack((xy, m.vertices[:, 2])),
                                           m.faces.copy(), process=False)


class Fit(NamedTuple):
    boss: np.ndarray             # signed clearances; negative means interference
    wall: np.ndarray
    floor: np.ndarray
    bore: np.ndarray
    bite: np.ndarray
    split: np.ndarray
    clamp_error: np.ndarray


def races(stock):
    """Read a string of unprocessed chord or fish vertices in punch order."""
    return np.concatenate([np.asarray(v)[12 if len(v) == 156 else 8:].reshape(-1, 6, 12, 3)
                           for v in stock])


def _inside(walls, probes, *, closed=True):
    """Least signed distance of any probe to any inward XY half-plane."""
    edges = walls[:, :, :2]
    if closed:
        edges = np.concatenate([edges, edges[:, :1]], axis=1)
    normals = _unit(np.diff(edges, axis=1)[:, :, ::-1]*[-1., 1.])
    delta = probes[:, None, :, :2]-edges[:, :-1, None]
    return np.einsum('nijk,nik->nij', delta, normals).min(axis=(1, 2))


def splice_fit(chords, fish, rings, bolts):
    """Gauge the two timbers independently, along Z (prismatic cuts).

    Test steel inside wood *and wood inside steel*. The mouth of the C
    divides one flat into two; do not span it with an imaginary chord.
    Read both rims of the drilled hole and both levels of each annular cut.
    Inputs are batches of raw GLB vertices in member order, not centroids.
    """
    pair = races(chords), races(fish)
    band = np.asarray(rings).reshape(-1, 14, 4, 3)
    bolt = np.asarray(bolts).reshape(-1, 6, 12, 3)
    if not (len(pair[0]) == len(pair[1]) == len(band) == len(bolt)):
        raise ValueError('incomplete splice')
    boss, wall, floor, bore, bite, error = [], [], [], [], [], []
    for i, wood in enumerate(pair):
        inner, outer = band[:, :, i], band[:, :, 3-i]
        for j in (0, 1):
            boss.append(_inside(inner, wood[:, 2+j], closed=False))
            wall.append(_inside(wood[:, 4+j], outer))
            bore.append(_inside(wood[:, j], bolt[:, i+2]))
        s = 1-2*i
        edge = np.hstack([inner[:, :, 2], outer[:, :, 2]])
        floor.append((s*edge).min(axis=1)-(s*wood[:, 3:5, :, 2]).max(axis=(1, 2)))
        bite.append((s*wood[:, 1, :, 2]).min(axis=1)-(s*edge).max(axis=1))
        error.append(abs(wood[:, 0, :, 2]-bolt[:, 1+3*i, :, 2]).max(axis=1))
    error.append(abs(pair[0][:, 5, :, 2]-pair[1][:, 5, :, 2]).max(axis=1))
    opening = np.linalg.norm(band[:, 0]-band[:, -1], axis=2).min(axis=1)
    return Fit(*(np.minimum.reduce(a) for a in (boss, wall, floor, bore, bite)),
               opening, np.maximum.reduce(error))


def _truss():
    """Posts meet the re-entrant corner of each butt. Clip diagonals to both
    posts and both chords instead of running their ends through the arrises.
    """
    low = P+(FLANGE-DEPTH)*MITRE
    high = P-FLANGE*MITRE
    a, b = low[:-1]+.12*T, low[1:]-.12*T
    c, d = high[1:]-.12*T, high[:-1]+.12*T
    for p in (a, d):
        p[0] += T[0]*(LAND/T[0, 1]-.12)
    for p in (b, c):
        p[-1] -= T[-1]*(LAND/abs(T[-1, 1])-.12)
    for i in range(1, PANELS):
        yield 'post', extrude_profile([b[i-1], low[i], a[i], d[i], high[i], c[i-1]], .24)
    for i, corners in enumerate(zip(a, b, c, d)):
        quad = np.roll(corners, i%2, axis=0)
        profile = []
        for k in (0, 2):
            corner = quad[k]
            for j in (-1, 0, 1):
                profile.append(corner+.047*(quad[(k+j)%4]-corner))
        yield 'web', extrude_profile(profile, .18)


def sleeper(side):
    """Raked gain for each chord. Insert from the side of the arch (Z)."""
    i = 0 if side < 0 else -1
    x = P[i, 0]-.5*DEPTH*MITRE[i, 0]
    y = HEEL+LAND
    slope = T[i, 0]/T[i, 1]
    profile = [(x-2.88, HEEL-.54), (x+2.88, HEEL-.54), (x+2.88, y)]
    for level in ((-DEPTH, 0.) if side < 0 else (0., -DEPTH)):
        u = P[i, 0]+level*MITRE[i, 0]
        w = abs(FLANGE*MITRE[i, 0])
        profile.extend([(u+w+LAND*slope, y), (u+w, HEEL), (u-w, HEEL), (u-w+LAND*slope, y)])
    return extrude_profile([*profile, (x-2.88, y)], .84)


def heel_fit(side, sill, outer, inner):
    """Register both toes against pocket floors and inclined cheeks.

    Return maximum XY mismatch, bearing area, Z end reserve and signed
    sideways throw required to lift the feet through the mouths of the cuts.
    """
    lips = np.asarray(sill).reshape(2, 12, 3)[:, 3:11].reshape(2, 2, 4, 3)
    error, area, reserve, throw = 0., 0., np.inf, []
    for slot, chord in zip(lips.transpose(1, 0, 2, 3),
                           (inner, outer) if side < 0 else (outer, inner)):
        ends = np.asarray(chord)[:8].reshape(2, 2, 2, 3)[::-side]
        toe, far = ends[:, :, ::-side]
        # Both Z arrises of both walls. #0 and #3 are the high lips.
        mouth = slot[:, [0, 3]]
        floor = slot[:, 1:3]
        rake = (far[:, :, 0]-toe[:, :, 0])/(far[:, :, 1]-toe[:, :, 1])
        dx = (mouth[:, :, 1]-toe[:, :, 1])*rake
        throw.extend(dx.ravel())
        error = max(error, abs(floor[:, :, :2]-toe[:, :, :2]).max(),
                    abs(toe[:, :, 0]+dx-mouth[:, :, 0]).max())
        reserve = min(reserve, toe[:, :, 2].min()-slot[:, :, 2].min(),
                      slot[:, :, 2].max()-toe[:, :, 2].max())
        area += np.ptp(toe[:, :, 0])*np.ptp(toe[:, :, 2])
    return error, area, reserve, np.mean(throw)


def arch():
    yield from stringer(0.)
    yield from stringer(-DEPTH)
    yield from _truss()
    for side in SIDES:
        bed = sleeper(side)
        yield 'sleeper', bed
        x = bed.bounds[:, 0].mean()
        y = HEEL-.54
        for sign in SIDES:
            a, b = x+2.31*sign, x+.44*sign
            yield 'bent', extrude_profile([(a-.40, 0), (a+.40, 0), (b+.40, y), (b-.40, y)], .67)
        yield 'tie', block(x-2.8, x+2.8, 1.8, 2.14, -.55, -.335)
        yield 'tie', block(x-2.8, x+2.8, 1.8, 2.14, .335, .55)
    # Bearers straddle the first mitre on either side of the crown.
    for side in SIDES:
        x = (P[11]-(DEPTH+FLANGE)*MITRE[11])[0]*side
        for sign in SIDES:
            u = x+.64*sign
            j = (10 if sign < 0 else 11) if side > 0 else (8 if sign < 0 else 9)
            edge = P[j]-(DEPTH+FLANGE)*MITRE[j]
            y = edge[1]+(u-edge[0])*T[j, 1]/T[j, 0]
            top = y+.055*T[j, 1]/T[j, 0]
            yield 'hanger', extrude_profile([(u-.055, 42), (u+.055, 42),
                                              (u+.055, top), (u-.055, 2*y-top)], .16)
        yield 'crosshead', block(x-.86, x+.86, 41.82, 42, -.105, .105)


def _skew(a, b, width, thickness):
    """Diagonal board, plumb ends; width measured horizontally."""
    x, y = a
    u, v = b
    w = width/2
    return extrude_profile([(x-w, y), (x+w, y), (u+w, v), (u-w, v)], thickness)


def _strip(i, start, stop, inner, outer, length):
    """One cassette between successive offset roof lines."""
    a, b = P[i:i+2], MITRE[i:i+2]
    profile = [(1-s)*(a[0]+b[0]*t)+s*(a[1]+b[1]*t)
               for s, t in ((start, inner), (stop, inner), (stop, outer), (start, outer))]
    return extrude_profile(profile, length)


class Bridging(NamedTuple):
    lap: np.ndarray             # individual cleat footprints on the two outer chords
    gap: float                  # worst axial mismatch at either interface
    margin: float               # least distance from a brace tip to a cleat edge
    separation: float           # signed distance between the two layers of bracing


def wind_fit(near, far, cleats, braces):
    """One panel between two arches. X has four cleats; K shares the far one.

    Check projected laps and axial seating separately. The unperforated
    chord face between the fish is a strip: recover its arrises from the
    two cuts, not the nominal normal. Reject stock reaching into a splice.
    The brace faces run parallel to the chord, in two distinct layers.
    """
    if len(cleats) not in (3, 4) or len(braces) != 2:
        raise ValueError('incomplete wind panel')
    feet, gap, margin = [], 0., np.inf
    pair = np.asarray(braces)
    for side, chord in enumerate((near, far)):
        end = 4 if len(chord) == 80 else 8
        face = np.asarray(chord)[np.array([0, end, end+1, 1])+2*(1-side)]
        t = _unit(face[1, :2]-face[0, :2])
        n = t[::-1]*[-1., 1.]
        thickness = (face[3, :2]-face[0, :2]) @ n
        pads = np.asarray(cleats[:2] if not side else cleats[2:]).reshape(-1, 2, 4, 3)
        for back in pads[:, side]:
            xy = back[:, :2]
            if min(((xy-face[0, :2]) @ t).min(), ((face[1, :2]-xy) @ t).min()) < FISH_END:
                raise ValueError('cleat in splice zone')
            p = clip(xy, (xy-face[0, :2]) @ n)
            feet.append(area(clip(p, thickness-(p-face[0, :2]) @ n)) if len(p) else 0.)
            gap = max(gap, abs(back[:, 2]-face[:, 2]).max())

        tips = pair[:, [3, 2, 6, 7] if side else [0, 1, 5, 4]]
        # At the far end an X swaps pads, a K doubles up on the middle pad.
        seats = pads[[0, 1] if not side else [-1, 0], 1-side]
        gap = max(gap, abs(seats[:, :, 2]-tips[:, :, 2]).max())
        margin = min(margin, _inside(seats, tips).min())
    depth = pair[:, :, :2] @ n
    return Bridging(np.array(feet), gap, margin, depth[0].min()-depth[1].max())


def bay(braced):
    """One longitudinal bay, centred on Z=0. Offset crossed wind braces."""
    for i in range(PANELS):
        for j in range(3):
            s = (j+.5)/3
            yield 'purlin', _strip(i, s-.013, s+.013, FLANGE, .48, BAY)
        for j in range(5):
            role = 'daylight' if i in (2, 17) and j in (1, 2) else 'deck'
            yield role, _strip(i, j/5, (j+1)/5, .48, .545, BAY)
        if braced or i in K_PANELS:
            # X in wind bays, K at the longitudinal lines of bridging.
            # Keep the cleats past the fish and extend them 160 mm onto
            # the chord face. Stopping at FLANGE would give line contact.
            w = np.linalg.norm(P[i+1]-P[i])
            setback = FISH_END+.32
            h = BAY/2-.30
            for sign in SIDES:
                for pos in ((setback, w-setback) if braced or sign < 0 else (w/2,)):
                    foot = [P[i]+(pos+dx)*T[i]-r*N[i] for dx, r in (
                        (-.14, .56), (.14, .56), (.14, .04), (-.14, .04))]
                    yield 'cleat', moved(extrude_profile(foot, .18), dz=sign*(h+.09))
            for s in SIDES:
                a = w/2+s*(w/2-setback)
                brace = _skew((a, -h), (w-a if braced else w/2, h), .16, .12)
                x, z, r = brace.vertices.T
                xy = P[i]+x[:, None]*T[i]-(.41+.062*s+r[:, None])*N[i]
                yield 'wind', trimesh.Trimesh(np.column_stack((xy, z)), brace.faces, process=False)

    for side in SIDES:
        x = side*(P[11]-(DEPTH+FLANGE)*MITRE[11])[0]
        for i in range(-2, 3):
            u = x+i*.208
            yield 'walk', block(u-.101, u+.101, 42, 42.12, -BAY/2, BAY/2)
        for s in SIDES:
            u = x+s*.55
            for y in (42.64, 43.19):
                yield 'rail', block(u-.035, u+.035, y, y+.068, -BAY/2, BAY/2)
        yield 'trolley', block(x-.072, x+.072, 41.49, 41.76, -BAY/2, BAY/2)
        for y in (41.43, 41.76):
            yield 'flange', block(x-.18, x+.18, y, y+.06, -BAY/2, BAY/2)
        # Glazed skirt, narrow run of lights above the doors of the shops.
        u = side*45.405
        for j in range(6):
            z = BAY*(j/6-.5)
            yield 'skirt', block(u-.055, u+.055, 0, 4.22, z, z+BAY/6)
            yield 'daylight', block(u-.026, u+.026, 4.22, 5.68, z+.082, z+BAY/6)
            yield 'mullion', block(u-.084, u+.084, 4.22, 5.68, z, z+.082)
        yield 'eave', block(u-.155, u+.155, 5.68, HEEL, -BAY/2, BAY/2)
        u = side*45.05
        yield 'edge', block(u-.2, u+.2, HEEL-.19, HEEL, -BAY/2+.42, BAY/2-.42)
        # Longitudinal louvred ridge monitor on the crown flats.
        x = side*1.42
        for j in range(7):
            y = 51.69+j*.30
            yield 'louvre', block(x-.12, x+.12, y, y+.22, -BAY/2+.14, BAY/2)
        foot = P[10, 1]+.545*MITRE[10, 1]
        u, v = (1.42-.125), (1.42+.125)
        yield 'curb', moved(extrude_profile([
            (side*q, foot+q*T[10, 1]/T[10, 0] if base else 54.13-q*.42/1.91)
            for q, base in ((u, True), (v, True), (v, False), (u, False))], .14), dz=.07-BAY/2)
        yield 'hood', extrude_profile(
            [(0, 54.13), (side*1.91, 53.71), (side*1.91, 53.85), (0, 54.27)], BAY)


WIDTH, HEIGHT = 37*FT, 120*FT
LIMIT = 544*FT                   # outside edge of the guide box
TRACK = LIMIT-2.4
RUN = 45.12
PARK = 44.84-WIDTH/2
TRACK_Y = .10
GUIDE = .108                     # half clear channel
SHOE = .10                       # half depth of the sliding tongue
LANE_STEP = 1.08


def travel(lane, side):
    """Closed centre and signed travel to the common stack behind the jamb."""
    if lane not in range(3) or side not in SIDES:
        raise ValueError('door lane')
    x = WIDTH/2+lane*(WIDTH-.17)
    return side*x, side*(PARK-x)


def cheek(side, knots=None):
    """One lip, continuous piecewise-linear plan. Inner arris first in each cut."""
    if knots is None:
        knots = [(-RUN, GUIDE), (RUN, GUIDE)]
    x, gap = np.asarray(knots).T
    if side not in SIDES or not np.all(np.diff(x) > 0) or not np.all((0 < gap) & (gap < .23)):
        raise ValueError('guide geometry')
    low, high = HEIGHT-.39, HEIGHT+.05
    cuts = [[(u, low, side*d), (u, high, side*d), (u, high, side*.23), (u, low, side*.23)]
            for u, d in knots]
    return shell(np.asarray(cuts)[:, [0, 1, 2, 3] if side > 0 else [1, 0, 3, 2]])


class Sweep(NamedTuple):
    gap: float
    first: float                 # first and last fouling strokes (not a union)
    last: float                  # +inf, -inf when free
    overlap: float


def sweep(shoe, cheeks, stroke):
    """Continuous clearance of a prismatic top shoe translated along X.

    Clip each rail facet to the UNION of all positions of the tongue, not
    just an endpoint pair or a sequence of frames. Solve for entry and exit
    at the zeroes of the linear gap. Rail ends must cover the entire run.
    """
    a, y, lo = np.min(shoe, axis=0)
    b, top, hi = np.max(shoe, axis=0)
    start, stop = a+min(stroke, 0), b+max(stroke, 0)
    first, last, gap, overlap = np.inf, -np.inf, np.inf, np.inf
    if len(cheeks) != 2:
        raise ValueError('missing cheek')
    for s, rail in zip(SIDES, cheeks):
        lip = np.asarray(rail).reshape(-1, 4, 3)[:, :2]
        x = lip[:, 0, 0]
        if x[0] > start or x[-1] < stop or not (np.diff(x) > 0).all():
            raise ValueError('shoe runs off guide')
        depth = min(top, lip[:, :, 1].max())-max(y, lip[:, :, 1].min())
        if depth <= 0:
            raise ValueError('shoe below guide')
        overlap = min(overlap, depth)
        for edge in lip.transpose(1, 0, 2):
            g = s*(edge[:, 2]-(lo if s < 0 else hi))
            u = np.r_[start, x[(start < x) & (x < stop)], stop]
            d = np.interp(u, x, g)
            gap = min(gap, d.min())
            for p, q, left, right in zip(u, u[1:], d, d[1:]):
                if min(left, right) >= 0:
                    continue
                if stroke == 0:
                    first, last = 0., 1.
                    continue
                if max(left, right) >= 0:
                    root = p+(q-p)*left/(left-right)
                    if left < 0:
                        q = root
                    else:
                        p = root
                enter, leave = sorted(((p-b)/stroke, (q-a)/stroke))
                first, last = min(first, max(0., enter)), max(last, min(1., leave))
    return Sweep(gap, first, last, overlap)


def leaf():
    """Two bogies, two guide shoes and a braced, panelled door on centre."""
    a = WIDTH/2
    top = HEIGHT-.58
    for s in SIDES:
        x = s*4.32
        yield 'shoe', block(x-.105, x+.105, top, HEIGHT, -SHOE, SHOE)
        for dx in (-.42, .42):
            yield 'wheel', moved(shell([_xyz(.26*_DIE, z) for z in (-.078, .078)]),
                                 x+dx, TRACK_Y+.26)
        yield 'bogie', block(x-.95, x+.95, TRACK_Y+.52, .93, -.31, .31)
        yield 'stile', block(s*(a-.16)-.16, s*(a-.16)+.16, .93, top, -.25, .25)
    base = np.linspace(.93, top-.32, 11)
    for i, y in enumerate(base):
        yield 'girt', block(-a+.32, a-.32, y, y+.32, -.25, .25)
        if i == 10:
            break
        h = base[i+1]
        for j in (-1, 0, 1):
            x = j*(a-.39)/2
            yield 'stud', block(x-.07, x+.07, y+.32, h, -.18, .18)
        for s in SIDES:
            x, u = s*.19, s*(a-.45)
            if i%2:
                x, u = u, x
            yield 'diagonal', moved(_skew((x, y+.32), (u, h), .21, .068), dz=-.216)
        if i in (2, 7):
            for j in range(8):
                x = a*(j/4-1)
                yield 'light', block(x, x+a/4, y, h, .25, .29)
                yield 'bar', block(x, x+.067, y, h, .29, .345)
        else:
            for j in range(4):
                x = a*(j/2-1)
                yield 'skin', block(x, x+a/2, y, h, .25, .305)
    yield 'skin', block(-a, a, .62, .93, .31, .355)
    yield 'skin', block(-a, a, top-.32, top, .25, .305)


def doors(fraction):
    if not 0 <= fraction <= 1:
        raise ValueError('stroke fraction')
    panel = list(leaf())
    for i in range(3):
        z = TRACK+(i-1)*LANE_STEP
        yield 'track', block(-RUN, RUN, 0., TRACK_Y, z-.058, z+.058)
        for s in SIDES:
            yield 'guide', moved(cheek(s), dz=z)
        for s in SIDES:
            x, dx = travel(i, s)
            for role, mesh in panel:
                yield role, moved(mesh, x+dx*fraction, dz=z)


def end_frame():
    """Splay the last arch out to the square shoulders of the rolling portal."""
    z = LIMIT-7.
    y = 145*FT
    # The fan closes the changing section, not a semicircular end wall.
    corners = [(-45.13, HEEL), (-45.13, y), (45.13, y), (45.13, HEEL)]
    edges = [np.linspace(a, b, n, endpoint=False)
             for a, b, n in zip(corners, corners[1:], (5, 10, 5))]
    target = np.vstack((*edges, corners[-1]))
    normal = np.array([[-1, 0]]*5+[[-1, 1]]+[[0, 1]]*9+[[1, 1]]+[[1, 0]]*5)
    for i in range(PANELS):
        for j in range(3):
            quads = []
            for section, n, u, d in ((P, MITRE, ENDS, .545), (target, normal, z, 0.)):
                profile = [(1-t)*(section[i]+r*n[i])+t*(section[i+1]+r*n[i+1])
                           for t, r in ((j/3, d-.065), ((j+1)/3, d-.065),
                                        ((j+1)/3, d), (j/3, d))]
                quads.append(_xyz(profile, u))
            # Scarf the twist on the SAME diagonal on both skins and on
            # the meeting edges of adjacent cassettes. Opposite diagonals
            # would turn these thin boards through themselves.
            panel = shell(quads)
            panel.faces[2:6] = [[2, 6, 5], [2, 5, 1], [3, 7, 6], [3, 6, 2]]
            yield 'fan', panel
    soffit = HEIGHT+.05
    for s in SIDES:
        x = s*39.49
        u = s*45.13
        yield 'return', block(u-.10, u+.10, 0, HEEL, ENDS+.42, z)
        yield 'return', block(u-.10, u+.10, 0, HEEL-.54, ENDS, ENDS+.42)
        for j in SIDES:
            v = x+j*4.86
            yield 'tower', block(v-.72, v+.72, 0, soffit, z, z+2.64)
        for j in range(6):
            h, k = soffit*j/6, soffit*(j+1)/6
            yield 'transom', block(x-4.14, x+4.14, h, h+.54, z, z+2.64)
            for l in SIDES:
                yield 'strut', moved(_skew((x-l*3.78, h+.54), (x+l*3.78, k), .66, .58),
                                     dz=z+1.32+l*.32)
    # Head girder with continuous underside bolted over the guide cheeks.
    yield 'box', block(-45.13, 45.13, soffit, soffit+.48, z, LIMIT)
    yield 'box', block(-45.13, 45.13, y-.34, y, z, LIMIT)
    for j in range(24):
        x = 45.13*(j/12-1)
        w = 45.13/12
        yield 'boxpost', block(x, x+.28, soffit+.48, y-.34, z, LIMIT-.14)
        a, b = x+.46, x+w-.18
        for u in (z+.23, LIMIT-.42):
            yield 'boxweb', moved(_skew((a, soffit+.48), (b, y-.34), .28, .42), dz=u)
        for k in range(5):
            h = soffit+.48+k*(y-.34-soffit-.48)/5
            yield 'fascia', block(x, x+w, h, h+(y-.34-soffit-.48)/5, LIMIT-.14, LIMIT)


def schedule():
    """Repeated stock, then its longitudinal offset. No copies until placement."""
    rib = list(arch())
    bays = [list(bay(wind)) for wind in (False, True)]
    for i in range(51):
        z = (i-25)*BAY
        yield rib, z
        if i < 50:
            yield bays[i%10 in (0, 9)], z+.5*BAY


def members():
    """Near doors parked, far doors closed. Centrelines from -500 to +500 ft."""
    for kit, z in schedule():
        for role, mesh in kit:
            yield role, moved(mesh, dz=z)
    for s in SIDES:
        for stream in (end_frame(), doors(float(s > 0))):
            for role, mesh in stream:
                if s < 0:
                    mesh = trimesh.Trimesh(mesh.vertices*[1, 1, -1], mesh.faces[:, ::-1], process=False)
                yield role, mesh
