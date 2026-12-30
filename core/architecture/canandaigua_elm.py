"""Western Finger Lakes · seventeenth-century Seneca longhouse study (Y up, m).

Not a site plan. For proportions, paired households, two tiers, elm bark,
end entries and vents see https://ganondagan.org/Visit/Bark-Longhouse .
The packed bands, faceting of the bent stock and double enclosure are
interpretations. The short house at (11, -13) is still at the framing stage.
"""
from math import cos, pi, sin, tan

import numpy as np
import trimesh

from .garan import place
from .kigumi import block
from .woolhall import cut_stock


# X, Z, number of 4.8 m bays, enclosed
HOUSES = ((-21, 4, 5, True), (-10.5, 3.6, 8, True), (0, 0, 10, True),
          (10.5, 11, 5, True), (11, -13, 3, False), (21, -1.2, 6, True))
SIDES = (-1, 1)
BAY = 4.8
STEP = pi/20
T = tan(STEP/2)
# Clear even the offset diagonal turns, not just the cheeks on the centreline.
VENT = .60 - .12 - .020
# Each facet is tangent to a three metre circle centred at the spring.
# +/-10 are straight walls: their local tangents run vertically.
GIRTS = [(k, 0) for k in (3, 6, 9)] + [(10, h) for h in (1.45, 3.03)]
# Do not trap an outer batten in the same seat as a girt lashing.
LATHS = [(k, 0) for k in (1, 4, 5, 7, 8)] + [(10, h) for h in (.3, 1.1, 2.2, 3.19)]


def facet(mesh, k, h=0):
    """X tangential, Y out from the sapling axis, Z down the house."""
    c, s = cos(k*STEP), sin(k*STEP)
    x, y, _ = mesh.vertices.T
    x[:], y[:] = c*x+s*(3+y), (h or 3)+c*(3+y)-s*x
    return mesh


def shell(rings, *, closed=False):
    """Skin homologous sections, either capped at both ends or swept shut."""
    rings = np.asarray(rings)
    n, m, _ = rings.shape
    a = np.arange(n*m).reshape(n, m)
    b = np.roll(a, -1, axis=1)
    quads = np.stack([a, b, np.roll(b, -1, axis=0), np.roll(a, -1, axis=0)], axis=2)
    if not closed:
        quads = quads[:-1]
    faces = quads.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    if not closed:
        fan = np.array([[0, j, j+1] for j in range(1, m-1)])
        faces = np.vstack([faces, fan[:, ::-1], (n-1)*m+fan])
    return trimesh.Trimesh(rings.reshape(-1, 3), faces, process=False)


def arch(section, stop):
    """Sweep from the left foot. The same mitres serve pole, bark and hoop."""
    # Stock is specified clockwise in (outward distance, Z); wind along travel.
    r, z = np.asarray(section)[::-1].T
    r = 3+r
    foot = np.column_stack((-r, np.full_like(r, -.48), z))
    return shell([foot] + [np.column_stack((r*sin(a)/cos(STEP/2), 3+r*cos(a)/cos(STEP/2), z))
                           for a in np.arange(-9.5, stop+1)*STEP] +
                 ([foot*[-1, 1, 1]] if stop == 9.5 else []))


def belt(w, bias=0):
    """Closed elm fibre around the convex hull of two octagons.

    Shear X by +/-Z for the two diagonals. At |Z| <= 24 mm their
    footprints overlap; lift the second one full thickness on BOTH faces,
    returning to bearing before the chamfers. No lift on the plain turns.
    """
    rings = []
    for side in SIDES:
        for z, y in [(-.12, .03), (-.09, .06), (-.065, .06), (-.024, .06),
                     (.024, .06), (.065, .06), (.09, .06), (.12, .03)]:
            lift = w if bias == -1 and abs(z) <= .024 else 0
            r = y+lift
            outer = (z, r+w) if y == .06 else (z+np.sign(z)*w, r)
            rings.append([(bias*side*t+x, side*u, side*t) for (t, u), x in
                          [((z, r), -.024), ((z, r), .024), (outer, .024), (outer, -.024)]])
    return shell(rings, closed=True)


def bow(w=.014):
    """Two independent saplings; a five-facet lap along their flat cheeks."""
    if not .009 <= w <= .020:
        raise ValueError('packed bark thickness')
    left = arch([(-.03, -.12), (-.06, -.09), (-.06, -.03), (-.03, 0),
                 (.03, 0), (.06, -.03), (.06, -.09), (.03, -.12)], 2.5)
    yield 'west', left
    yield 'east', left.copy().apply_scale([-1, 1, -1])
    yield 'under', facet(belt(w, 1), 0)
    yield 'over', facet(belt(w, -1), 0)
    for side in SIDES:
        yield 'turn', facet(belt(w), side*2)


def sling():
    """A diagonal turn around one pole and the longitudinal girt below it.
    Leave room at the return for the full strip width across the square rail.
    """
    rings = []
    half = [(.08, -.18, .012, -.012), (.08, -.06, .012, 0),
            (.06, -.03, .012, 0), (.06, .03, .012, 0), (.03, .06, 0, .012)]
    for s in SIDES:
        for z, y, dz, dy in half[::s]:
            rings.append([(s*t+x, r, s*t) for t, r, x in
                          [(z, y, -.02), (z, y, .02), (z+dz, y+dy, .02), (z+dz, y+dy, -.02)]])
    return shell(rings[::-1], closed=True)


def lattice():
    yield from bow()
    tie = sling()
    for s in SIDES:
        for k, h in GIRTS:
            yield 'sling', facet(tie.copy().apply_translation([0, 0, s*.06]), s*k, h)


def girt_run(bays):
    """Scarf along the tangent for 360 mm. Bind across both ends of the splice."""
    binding = cut_stock([-.072, -.06, .06, .072], [-.192, -.18, -.06, -.048],
                        [-.024, .024], lambda i, j, k: i != 1 or j != 1)
    for i in range(bays):
        a = BAY*(i-bays/2)
        m = block(-.06, .06, -.18, -.06, a, a+BAY)
        x, _, z = m.vertices.T
        if i:
            z[z < a+1] += 3*x[z < a+1]
            for side in SIDES:
                yield 'splice', binding.copy().apply_translation([0, 0, a+side*.12])
        if i+1 < bays:
            z[z > a+1] += 3*x[z > a+1]
        yield 'girt', m


def frame(bays, covered):
    run = list(girt_run(bays))
    length = BAY*bays/2
    for s in SIDES:
        for k, h in GIRTS:
            for role, m in run:
                yield role, facet(m.copy(), s*k, h)
        for k, h in LATHS:
            for i in range(bays):
                a = BAY*i-length
                yield 'batten', facet(block(-.046, .046, .06, .105, a, a+BAY), s*k, h)
                if covered:
                    yield 'clamp', facet(block(-.035, .035, .14, .195, a, a+BAY), s*k, h)
    parts = list(lattice())
    if covered:
        parts.append(('hoop', arch([(.195, -.035), (.195, .035), (.245, .035), (.245, -.035)], 9.5)))
    for i in range(4*bays):
        z = .6+1.2*i-length
        for role, m in parts:
            yield role, m.copy().apply_translation((0, 0, z))


BARK = ('elm', 'grey', 'russet', 'ash', 'ochre')


def course(k, joints, wall=None):
    """Half-thickness rebates, 100 mm overlap; square cuts at the open ends.

    Fold the two layers onto the *same* bisectors as the bows. Even the
    transition from vertical side to curved roof has no wedge-shaped gap.
    """
    for i, (a, b) in enumerate(zip(joints, joints[1:])):
        zs = ([a-.05, a+.05] if i else [a]) + ([b-.05, b+.05] if b != joints[-1] else [b])
        m = cut_stock([-1, 1], [.105, .1225, .14], zs,
                      lambda u, v, w: not (i and w == 0 and v or
                                           b != joints[-1] and w == len(zs)-2 and not v))
        x, y, _ = m.vertices.T
        if wall is None:
            x *= (3+y)*T
        else:
            s = np.sign(k)
            lo, hi = wall
            x[:] = s*np.where(s*x > 0, 3-lo, 3-hi if hi else -(3+y)*T)
        yield facet(m, k)


def vent():
    """Open smoke hole. A loose bark cover leans out against two props."""
    lip = 3.14*T
    for s in SIDES:
        a, b = sorted((s*VENT, s*.54))
        yield 'rim', block(-lip, lip, 6.14, 6.29, a, b)
        cheek = block(lip, .39, 6.14, 6.29, -.54, .54)
        x, y, _ = cheek.vertices.T
        low = y < 6.2
        y[low] = 3+(3.14-x[low]*sin(STEP))/cos(STEP)
        yield 'rim', cheek.apply_scale([s, 1, 1])
        prop = block(.48, .52, 6.16, 6.55, s*.4-.018, s*.4+.018)
        x, y, _ = prop.vertices.T
        low = y < 6.2
        y[low] = 3+(3.195-x[low]*sin(STEP))/cos(STEP)
        y[~low] = 6.29+(x[~low]-.334)/.66
        yield 'prop', prop
    lid = block(.28, .334, 6.29, 6.925, -.526, .526)
    lid.vertices[:, 0] += .66*(lid.vertices[:, 1]-6.29)
    yield 'shutter', lid


def envelope(seed):
    """One hearth bay. Break joints on consecutive courses."""
    levels = (0, .78, 1.58, 2.42, None)
    rows = [(k, None) for k in range(-9, 10) if k]
    rows += [(s*10, wall) for s in SIDES for wall in zip(levels, levels[1:])]
    for j, (k, wall) in enumerate(rows):
        d = .29*(-1)**(j+seed)
        sheets = course(k, [-2.4, d-1.2, d, d+1.2, 2.4], wall)
        for i, m in enumerate(sheets):
            yield BARK[(7*j+3*i+seed+j*i) % len(BARK)], m
    for s in SIDES:
        for m in course(0, sorted([VENT*s, 1.42*s, 2.4*s])):
            yield 'elm', m
    yield from vent()


def end(covered):
    """End frame at Z=0, facing +Z. Cut the infill to every roof facet."""
    r = 3.14

    def height(d):
        return 3 + min((r-d*sin(k*STEP))/cos(k*STEP) for k in range(10))

    for s in SIDES:
        for d in (.69, 1.31, 2.34, 2.9):
            yield 'jamb' if d == .69 else 'standard', block(
                s*d-.08, s*d+.08, -.62, height(d+.08), 0, .16)
    yield 'lintel', block(-.61, .61, 1.88, 2.04, 0, .16)
    if not covered:
        return
    yield 'verge', arch([(.14, 0), (.14, .195), (.195, .195), (.195, 0)], 9.5)
    cuts = [.61] + [r*sin((k+.5)*STEP)/cos(STEP/2) for k in range(10)]
    edges = sorted([s*p for s in SIDES for p in cuts])
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        start = 1.88 if -.61 <= a and b <= .61 else 0
        for j, base in enumerate(([0] if not start else []) + [1.88, 3]):
            high = 1.88 if not base else 3 if base < 3 else 6
            panel = block(a, b, base, high, .16, .195)
            if base == 3:
                for p in panel.vertices:
                    if p[1] == high:
                        p[1] = height(abs(p[0]))
            yield BARK[(i+3*j) % len(BARK)], panel
    for y, span in [(.36, 3.14), (1.5, 3.14), (1.96, 3.14), (2.87, 3.14),
                    (3.55, 3.06), (4.45, 2.73), (5.54, 1.77), (5.99, .76)]:
        for a, b in ([(-span, -.61), (.61, span)] if y < 1.88 else [(-span, span)]):
            yield 'clamp', block(a, b, y-.045, y+.045, .195, .25)
    for s in SIDES:
        for d in (.66, 1.69, 2.61, 3.02):
            yield 'picket', block(s*d-.038, s*d+.038, 0, height(d+.038), .25, .32)


def upright():
    """One pair of housed ledgers, the lower bed and upper store sharing a post."""
    return cut_stock([-.06, 0, .06], [-.45, .48, .58, 2.22, 2.32, 3.48],
                     [-.06, .06], lambda i, j, k: not i or j not in (1, 3))


def roundwood(x, z, levels, n=8):
    """(Elevation, apothem) pairs, with flats on the cardinal axes."""
    a = (np.arange(n)*2+1)*pi/n
    return shell([np.column_stack((x+r*np.cos(a)/cos(pi/n), np.full(n, h),
                                   z-r*np.sin(a)/cos(pi/n))) for h, r in levels])


def household():
    """A family place at the east wall; mirror about the fire for its partner."""
    post = upright()
    for x in (1.27, 2.56):
        for z in SIDES:
            yield 'post', post.copy().apply_translation([x, 0, z*1.96])
        for y in (.48, 2.22):
            yield 'ledger', block(x, x+.092, y, y+.1, -2.14, 2.14)
    for y in (.58, 2.32):
        for i in range(-2, 3):
            yield 'joist', block(1.21, 2.73, y, y+.08, i*.9-.04, i*.9+.04)
        for i in range(9):
            x = 1.27+.156*i
            yield 'plank', block(x, x+.15, y+.08, y+.12, -1.90, 1.90)
    for i in range(19):
        z = .18*(i-9)
        yield ('reed', 'reed', 'reed', 'madder', 'straw')[i % 5], block(
            1.31, 2.62, .70, .727, z-.09, z+.09)
    for i in range(4):
        # Tapered splint baskets: hollow with a doubled rim, closed at the base.
        z = (i-1.5)*.84
        h = 2.87+i%2*.17
        yield 'splint', roundwood(1.87, z, [(2.44, .23), (h-.055, .32), (h-.055, .34),
                                          (h, .34), (h, .30), (2.47, .21)], 12)
    # Paired ears hanging by their husks from the drying pole over the aisle.
    yield 'dryer', block(1.13, 1.21, 3.17, 3.25, -2.16, 2.16)
    for i in range(9):
        z = (i-4)*.34
        y = 2.92-.075*(i % 3)
        yield 'husk', roundwood(1.17, z, [(y, .034), (3.17, .012)])
        for s in SIDES:
            ear = roundwood(1.17, z+s*.029, [(y-.26, .022), (y-.14, .052), (y, .029)])
            ear.vertices[:, 2] += s*(y-ear.vertices[:, 1])*.24
            yield 'maize' if (i+s) % 4 else 'flint', ear


def hearth():
    yield 'char', roundwood(0, 0, [(0, .54), (.035, .50)], 16)
    yield 'coal', roundwood(0, 0, [(.035, .38), (.085, .31)], 16)
    for i in range(3):
        y = .085+i*.084
        for s in SIDES:
            log = block(-.43, .43, y, y+.084, s*.195-.045, s*.195+.045)
            yield from place([('fuel', log)], 0, 0, i % 2)
    yield 'ember', roundwood(0, 0, [(.085, .142), (.21, .084), (.39, .027)])


def longhouse(bays, covered=True, seed=0):
    yield from frame(bays, covered)
    for side in SIDES:
        yield from place(end(covered), 0, side*BAY*bays/2, 2 if side < 0 else 0)
    if covered:
        for i in range(bays):
            z = (i+.5-bays/2)*BAY
            yield from place(envelope(i+seed), 0, z)
            yield from place(hearth(), 0, z)
            for turn in (0, 2):
                yield from place(household(), 0, z, turn)


def curtain(radius, count, height):
    """One palisade panel, outward face +Z, rails mitred on the radial planes."""
    pitch = 2*radius*tan(pi/40)/count
    for y in (.86, 2.61):
        rail = block(-1, 1, y-.078, y+.078, radius-.28, radius-.14)
        rail.vertices[:, 0] *= tan(pi/40)*rail.vertices[:, 2]
        yield 'rail', rail
    for i in range(count):
        h = height+.09*((i*7) % 5)
        x = (i+.5-count/2)*pitch
        stake = roundwood(x, radius, [(-.77, .14), (h, .14), (h+.42, .032)])
        yield ('pale', 'bark', 'pale', 'pole')[i % 4], stake


def enclosure():
    # The two clear panels on each ring do not align: enter sideways.
    for radius, count, height, gap in [(30.45, 15, 3.85, 1), (32.6, 16, 3.12, 19)]:
        panel = list(curtain(radius, count, height))
        for j in range(40):
            if j % 20 == gap:
                continue
            a = j*pi/20
            for role, stock in panel:
                m = stock.copy()
                x, _, z = m.vertices.T
                x[:], z[:] = x*cos(a)+z*sin(a), z*cos(a)-x*sin(a)
                yield role, m


def members():
    yield 'meadow', roundwood(0, 0, [(-1.18, 34.8), (0, 34.8)], 80)
    yield from enclosure()
    for i, (x, z, n, covered) in enumerate(HOUSES):
        yield from place(longhouse(n, covered, i), x, z)
