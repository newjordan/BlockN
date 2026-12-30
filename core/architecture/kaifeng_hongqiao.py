"""Hongqiao · a Northern Song market crossing on the Bian, metres, Y up.

An interpretation of the Rainbow Bridge motif in the Qingming scroll, not
an identification or measured reconstruction. In particular the profiles,
hewn stopped housings, deck, stalls and lowering tow mast are design choices.
X follows the road, Z the canal. The two polygons never need a river pier.
"""
from math import pi

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .garan import place
from .mannheim_multihalle import ribbon, section
from .woolhall import cut_stock
from .kigumi import block, solid, _U, _V, _W


# One unit of rise between the axes at EACH crossing. In half-span order:
# three-stick: 0 4 8 8; four-stick: 0 5 7 9. Thus every splice is high,
# every passing stick low, with the same room for a transverse log.
RISE = .56
POLYGONS = {3: ((-12, -4, 4, 12), (0, 8, 8, 0)),
            4: ((-12, -8, 0, 8, 12), (0, 5, 9, 5, 0))}
LOCKS = (-8, -4, 0, 4, 8)
LANES = tuple((3+i%2, .46*(i-11)) for i in range(23))
HALF = .17
PIVOT = np.array([-2.8, 1.72, 4.])


def axis(n, x):
    xs, ys = POLYGONS[n]
    return 1 + RISE*np.interp(x, xs, ys)


def crossing(x):
    """Log centre and rake of its beds (parallel to the passing timber)."""
    low = 4 if x in (-4, 4) else 3
    return axis(low, x)+RISE/2, axis(low, x+1)-axis(low, x)


def sticks(n):
    """Flat toe, three-face saddle on the back, split seats at the mitres."""
    xs, _ = POLYGONS[n]
    for a, b in zip(xs, xs[1:]):
        bottom = []
        for x, s in ((a, 1), (b, -1)):
            if abs(x) == 12:
                toe = .15/(axis(n, x+s)-1)
                end = [(x, .94), (x+s*toe, .94)]
            else:
                y, m = crossing(x)
                end = [(x, y+.18), (x+s*.16, y+.18+m*s*.16),
                       (x+s*.22, y+.12+m*s*.22), (x+s*.22, axis(n, x+s*.22)-.21)]
            bottom.extend(end[::s])
        top = [(b, axis(n, b)+.21)]
        if b-a == 8:
            x = (a+b)/2
            for u, cut in ((.22, 0), (.22, .05), (.16, .11), (-.16, .11), (-.22, .05), (-.22, 0)):
                top.append((x+u, axis(n, x+u)+.21-cut))
        yield extrude_profile(bottom+top+[(a, axis(n, a)+.21)], 2*HALF)


def locking_log(x):
    """A single octagonal baulk with alternating top and underside housings.

    Leave 120 mm of uncut wood between 40 mm deep housings. Shared ring vertices at every
    step close the triangular returns; the split top flat follows the mitre.
    """
    y, m = crossing(x)
    points, faces = {}, []

    def ring(z, low=.22, high=.22):
        loop = [(-.22, -.12), (-.16, -low), (.16, -low), (.22, -.12),
                (.22, .12), (.16, high), (0, high), (-.16, high), (-.22, .12)]
        return [points.setdefault((x+u, y+m*u+h, z), len(points)) for u, h in loop]

    def cap(row, z):
        c = points.setdefault((x, y, z), len(points))
        faces.extend((c, a, b) for a, b in zip(row, row[1:]+row[:1]))

    def join(p, q):
        for i in range(len(p)):
            a, b, c, d = p[i-1], p[i], q[i], q[i-1]
            # Opposite winding but same diagonal as extrude_profile across a bed.
            if a != d:
                faces.append((a, b, d))
            if b != c:
                faces.append((b, c, d))
        return q

    row = ring(-5.7)
    cap(row[::-1], -5.7)
    for n, z in LANES:
        depths = (.22, .18) if x in POLYGONS[n][0] else (.18, .22)
        row = join(row, ring(z-HALF))
        row = join(row, ring(z-HALF, *depths))
        row = join(row, ring(z+HALF, *depths))
        row = join(row, ring(z+HALF))
    row = join(row, ring(5.7))
    cap(row, 5.7)
    return trimesh.Trimesh(list(points), faces, process=False)


def weave():
    stock = {n: list(sticks(n)) for n in POLYGONS}
    for n, z in LANES:
        for m in stock[n]:
            yield 'three' if n == 3 else 'four', m.copy().apply_translation([0, 0, z])
    for x in LOCKS:
        yield 'lock', locking_log(x)


# Surfaces, not nominal centrelines. These routines also accept the triangles
# in world coordinates after GLB instancing and float32 quantisation.
def mismatch(a, b):
    """Symmetric worst nearest match of oppositely wound triangle sets."""
    if len(a) != len(b) or not len(a):
        return np.inf
    d = np.minimum.reduce([np.linalg.norm(a[:, None]-np.roll(b[:, ::-1], i, axis=1),
                                          axis=3).max(axis=2) for i in range(3)])
    return max(d.min(axis=0).max(), d.min(axis=1).max())


def engagement(timbers, log, x, z, split):
    """Bed error, fitted area and smaller of the two retaining shoulder areas."""
    t = log[abs(log[:, :, 2]-z).max(axis=1) < .21]
    normals = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    sense = 1 if split else -1
    bed = normals[:, 1]*sense > 1e-6
    if bed.sum() != (8 if split else 6):
        return np.inf, 0., 0.
    u = timbers[abs(timbers[:, :, 0]-x).max(axis=1) < .25]
    mate = np.cross(u[:, 1]-u[:, 0], u[:, 2]-u[:, 0])[:, 1]*sense < -1e-6
    stop = min(np.maximum(0, s*normals[:, 2]).sum() for s in (-1, 1))*.5
    return mismatch(t[bed], u[mate]), np.linalg.norm(normals[bed], axis=1).sum()*.5, stop


def continuity(left, right, x):
    """Corner separation at the butt above the log, independent of its bed."""
    def end(t):
        vertices = np.unique(t.reshape(-1, 3), axis=0)
        return vertices[np.argsort(abs(vertices[:, 0]-x))[:4]]
    d = np.linalg.norm(end(left)[:, None]-end(right), axis=2)
    return max(d.min(axis=0).max(), d.min(axis=1).max())


def soffit(triangles, low, high):
    """First limiting height for a strip swept the full length of the canal.

    Clip every triangle to the mast's X interval. Minima can occur at a
    vertex OR at an edge crossing either side of the strip, not just at a
    timber end. The mast head is level across its full breadth.
    """
    x = triangles[:, :, 0]
    t = triangles[(x.max(axis=1) >= low) & (x.min(axis=1) <= high)]
    x, y = t[:, :, 0], t[:, :, 1]
    h = y[(x >= low) & (x <= high)].min(initial=np.inf)
    u, v = np.roll(x, 1, axis=1), np.roll(y, 1, axis=1)
    for boundary in (low, high):
        mask = (x < boundary) & (u > boundary) | (x > boundary) & (u < boundary)
        f = (boundary-x[mask])/(u-x)[mask]
        h = min(h, (y[mask]+f*(v-y)[mask]).min(initial=np.inf))
    return h


# The two-metre road bays break pitch over the needles, not between them.
BENTS = np.arange(-16, 17, 2)
LEVELS = 7.18-.026*np.minimum(abs(BENTS), 6)**2-.35*np.maximum(abs(BENTS)-6, 0)


def road(x):
    return np.interp(x, BENTS, LEVELS)


def graded(a, b, h, k, c, d):
    m = block(a, b, h, k, c, d)
    m.vertices[:, 1] += road(m.vertices[:, 0])
    return m


def carriageway():
    for x in BENTS:
        level = road(x)-.67
        xs = [x-.14, x, x+.14]
        profile = [(xs[0], level), (xs[-1], level)]+[(a, road(a)-.37) for a in xs[::-1]]
        yield 'needle', extrude_profile(profile, 11.42)
        for n, z in LANES:
            if abs(x) < 12:
                if x in LOCKS and x not in POLYGONS[n][0]:
                    continue  # stay off the transverse log
                prop = [(a, axis(n, a)+.21) for a in xs]+[(xs[2], level), (xs[0], level)]
                yield 'prop', extrude_profile(prop, .24).apply_translation([0, 0, z])
            elif abs(x) == 12:
                a, b = sorted([x, x+np.sign(x)*.14])
                yield 'prop', block(a, b, 1.39, level, z-.12, z+.12)
        if x == 16:
            break
        for z in np.arange(-8, 9)*.65:
            yield 'stringer', graded(x, x+2, -.37, -.11, z-.085, z+.085)
        for j in range(10):
            a = x+.2*j
            for c, d in [(-5.5, -1.95), (-1.95, 1.95), (1.95, 5.5)]:
                yield 'plank' if j%3 else 'elm', graded(a, a+.199, -.11, 0, c, d)


def wharf():
    """Right bank pile grillage. The thrust sill and flat toe bed are distinct."""
    for x in (11.76, 12.30, 14, 16, 18):
        for i in range(-10, 11):
            z = .87*i
            yield 'pile', block(x-.135, x+.135, 0, .45, z-.135, z+.135)
        yield 'girt', block(x-.19, x+.19, .45, .62, -9, 9)
    yield 'bed', block(11.52, 12, .62, .94, -5.68, 5.68)
    yield 'sill', block(12, 12.58, .62, 1.39, -5.68, 5.68)
    for x in (14, 16):
        for i in range(-6, 7):
            z = i*.86
            yield 'pile', block(x-.13, x+.13, .62, road(x)-.67, z-.13, z+.13)
    y = road(16)
    for a, b, xs in [(-9, -5.71, (11.76, 14, 16, 18)), (5.71, 9, (11.76, 14, 16, 18)),
                     (-5.71, 5.71, (18,))]:
        for x in xs:
            for z in np.arange(a+.24, b, .88):
                yield 'pile', block(x-.13, x+.13, .62, y-.67, z-.13, z+.13)
            yield 'needle', block(x-.14, x+.14, y-.67, y-.37, a, b)
        left = 11.5 if len(xs) > 1 else 16
        for z in np.linspace(a+.17, b-.17, 7 if left < 16 else 17):
            yield 'stringer', block(left, 18.2, y-.37, y-.11, z-.08, z+.08)
        for x in np.arange(left, 18.19, .1):
            yield 'elm', block(x, x+.099, y-.11, y, a, b)
    for s in (-1, 1):
        for z in (6.1, 7.25, 8.4):
            yield 'pile', block(11.25, 11.52, 0, 3.15, s*z-.14, s*z+.14)
            for j in range(5):
                yield 'hemp', block(11.22, 11.55, 2.8+j*.05, 2.84+j*.05, s*z-.17, s*z+.17)


def standard(x, z):
    """A high striped wind pole with a forked silk streamer and bird vane."""
    y = road(x)+1.25
    for i in range(12):
        yield 'red' if i%2 else 'ivory', block(x-.072, x+.072, y+.36*i, y+.36*(i+1), z-.072, z+.072)
    yield 'gold', block(x-.13, x+.13, y+4.32, y+4.405, z-.13, z+.13)
    for i in range(15):
        for j, role in enumerate(('red', 'gold', 'red')):
            t = (i+_U)/15
            u = .072+2.35*t
            v = 3.06-.45*t+.24*(j+_V)
            if i == 14 and j == 1:
                continue
            w = .18*np.sin(t*7)+.024*_W
            yield role, solid(np.column_stack((x+u, y+v, z+w)))
    head = y+4.405
    yield 'ivory', block(x-.29, x+.29, head, head+.15, z-.1, z+.1)
    for d in (-1, 1):
        wing = block(x-.14, x+.08, head+.06, head+.11, z-.38+d*.48, z+.38+d*.48)
        wing.vertices[:, 1] += .34*(abs(wing.vertices[:, 2]-z)-.1)
        yield 'ink', wing
    yield 'ivory', block(x+.18, x+.27, head+.15, head+.46, z-.045, z+.045)
    yield 'gold', block(x+.27, x+.48, head+.40, head+.45, z-.04, z+.04)


def rails():
    for z in (-5.28, 5.28):
        for x in BENTS:
            yield 'red', graded(x-.08, x+.08, 0, 1.17, z-.08, z+.08)
            yield 'gold', block(x-.11, x+.11, road(x)+1.17, road(x)+1.25, z-.11, z+.11)
            if abs(x) == 8:
                yield from standard(x, z)
            if x == 16:
                break
            for y in (.11, .42, .93):
                yield 'red', graded(x+.08, x+1.92, y, y+.09, z-.064, z+.064)
            for j in range(8):
                a = x+.08+j*.23
                yield 'ivory', graded(a+.09, a+.14, .20, .42, z-.036, z+.036)
                # Paired chevrons, meeting at the waist of each diamond.
                for s in (-1, 1):
                    for half in (0, 1):
                        v = _V if half else 1-_V
                        m = block(a+.084, a+.114, 0, .21, z-.03, z+.03)
                        m.vertices[:, 0] += .032*(s > 0)+.076*s*v
                        m.vertices[:, 1] += road(m.vertices[:, 0])+.51+.21*half
                        yield 'gold', m


def umbrella(x, y, z, colour):
    """Faceted paper parasol: gores share their radial edges, ribs below."""
    yield 'bamboo', block(x-.042, x+.042, y-2.45, y-.065, z-.042, z+.042)
    yield 'gold', block(x-.07, x+.07, y-.065, y-.025, z-.07, z+.07)
    yield 'gold', block(x-.041, x+.041, y-.025, y+.16, z-.041, z+.041)
    for j in range(24):
        for r, t, h, k in [(.06, .51, 0, -.12), (.51, 1.22, -.12, -.48)]:
            def fan(u, base, depth):
                dx = (1-u)*np.sin(j*pi/12)+u*np.sin((j+1)*pi/12)
                dz = (1-u)*np.cos(j*pi/12)+u*np.cos((j+1)*pi/12)
                radius = r+(t-r)*_W
                return solid(np.column_stack((x+radius*dx, y+base+h+(k-h)*_W+depth*_V, z+radius*dz)))
            yield colour if j%4 else 'ivory', fan(_U, 0, .023)
            yield 'bamboo', fan(.4+.2*_U, -.025, .025)
        yield colour, solid(np.column_stack((
            x+(1.20+.02*_W)*np.sin((j+_U)*pi/12), y-.58+.1*_V,
            z+(1.20+.02*_W)*np.cos((j+_U)*pi/12))))


def screen(x, y, z):
    """Reed drop threaded between six pairs of flat cords."""
    for j in range(45):
        top = y-j*.024
        yield 'reed' if j%6 else 'straw', block(x-1.2, x+1.2, top-.016, top, z-.006, z+.006)
    # Side by side at each turn, never occupying the same gap.
    j = np.repeat(np.arange(45), 2)
    heights = y-.024*j-np.tile([0, .016], 45)
    for u in np.linspace(-1.13, 1.13, 6):
        for s in (-1, 1):
            path = np.column_stack((np.full(j.shape, x+u+.01*s-.008), heights, z+.009*s*(-1.)**j))
            yield 'hemp', ribbon(section(path, np.array([0, 0, .003]), [.016, 0, 0]))


def lantern(x, y, z):
    yield 'hemp', block(x-.01, x+.01, y-.15, y, z-.01, z+.01)
    for h in (y-.48, y-.15):
        yield 'gold', block(x-.13, x+.13, h-.045, h, z-.13, z+.13)
    for j in range(12):
        w = (j+_U)*pi/6
        for k in (0, 1):
            r = .115+.064*(_V if k == 0 else 1-_V)+.014*_W
            yield 'red' if j%3 else 'ochre', solid(np.column_stack((
                x+r*np.sin(w), y-.48+.1425*(k+_V), z+r*np.cos(w))))
    yield 'red', block(x-.025, x+.025, y-.68, y-.525, z-.025, z+.025)


def awning(x, y, z, colour):
    for a in (x-1.27, x+1.27):
        yield 'bamboo', block(a-.045, a+.045, y-.09, y, z-1.1, z+1.1)
        yield 'bamboo', block(a-.04, a+.04, y, y+.25, z-.04, z+.04)
    for b in (z-.96, z+.96):
        eave = block(x-1.51, x+1.51, y, y+.344, b-.04, b+.04)
        eave.vertices[:, 1] -= .32*abs(eave.vertices[:, 2]-z)*_V/1.17
        yield 'bamboo', eave
    ridge = extrude_profile([(-.05, .25), (.05, .25), (.05, .344-.016/1.17),
                             (0, .344), (-.05, .344-.016/1.17)], 3.02)
    yield from place([('bamboo', ridge.apply_translation([0, y, 0]))], x, z, 1)
    yield from screen(x, y, z+.96*np.sign(z))
    for a in (x-.93, x+.93):
        yield from lantern(a, y, z-.96*np.sign(z))
    for i in range(18):
        a = x-1.53+.17*i
        for j in range(6):
            v = (j+_W)/3-1
            h = y+.07+.32*(1-abs(v))
            yield colour if i%5 else 'ivory', solid(np.column_stack((a+.17*_U, h+.025*_V, z+1.17*v)))
        for s in (-1, 1):
            b = z+1.17*s
            rafter = block(a+.056, a+.114, y+.344, y+.39, min(z, b), max(z, b))
            rafter.vertices[:, 1] -= .32*abs(rafter.vertices[:, 2]-z)/1.17
            yield 'bamboo', rafter
            yield colour if i%5 else 'ivory', block(a, a+.17, y-.13+.05*(i%2), y+.07, b-.013, b+.013)


def stall(x, z, index, quay=False):
    """Level counters stepped up the bridge. Trim each leg to the paving."""
    def ground(a):
        return road(16 if quay else a)

    def leg(a, b, top, r):
        m = block(a-r, a+r, 0, top, b-r, b+r)
        m.vertices[_V == 0, 1] = ground(m.vertices[_V == 0, 0])
        return 'bamboo', m

    s = np.sign(z)
    colour = ('jade', 'red', 'ochre', 'indigo')[index%4]
    level = ground(x)+1.04
    if index%3:
        for a in (x-1.27, x+1.27):
            for b in (z-.96, z+.96):
                yield leg(a, b, level+1.62, .045)
        yield from awning(x, level+1.71, z, colour)
    else:
        yield from umbrella(x, level+1.41, z+s*.47, colour)
    z -= .46*s
    for a in (x-.84, x+.84):
        for b in (z-.30, z+.30):
            yield leg(a, b, level-.13, .048)
        yield 'fir', block(a-.07, a+.07, level-.13, level-.052, z-.43, z+.43)
    for j in range(7):
        b = z-.42+j*.12
        yield 'elm', block(x-1.08, x+1.08, level-.052, level, b, b+.119)
    for j in range(6):
        a = x-.9+j*.36
        if index%2:
            for i in range(3):
                silk = ('ivory', 'jade', 'ochre', 'red', 'indigo')[(j+i)%5]
                h = level+.071*i
                yield silk, block(a-.15, a+.15, h, h+.071, z-.34, z+.34)
            for b in (z-.18, z+.18):
                yield 'hemp', block(a-.15, a+.15, level+.213, level+.228, b-.018, b+.018)
        else:
            for b in (z-.19, z+.19):
                h = level+.21+.07*(j%3)
                for role, lo, hi, r in [('clay', level, h, .138), ('ivory', h, h+.045, .15),
                                         ('gold', h+.045, h+.082, .04)]:
                    jar = trimesh.creation.cylinder(r, segment=[[a, lo, b], [a, hi, b]], sections=12)
                    yield role, jar


def market():
    for s in (-1, 1):
        for j, x in enumerate(range(-13, 16, 4)):
            yield from stall(x*s, 3.54*s, j+int(s > 0))
        for a in (-1, 1):
            yield from stall(14*a, 7.36*s, 1 if a == s else 2, quay=True)


def tow_mast(degrees):
    m = cut_stock([-.09, .09], [-.09, -.05, .05, .09], [-.23, -.05, .05, 8],
                  lambda i, j, k: j != 1 or k != 1)
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.radians(degrees), [1, 0, 0]))
    return m.apply_translation(PIVOT)


def lighter():
    """Flat-bottomed canal lighter, low cargo hood and pivoting tow mast."""
    x, y, z = PIVOT
    # Coordinates along the barge, with a fuller transom at the stern.
    for i in range(16):
        w = i+_W
        b = np.interp(w, [0, 2, 4, 12, 15, 16], [.5, 1.37, 1.56, 1.56, 1.33, 1.12])
        lift = .025*np.maximum(4-w, 0)**2+.02*np.maximum(w-12, 0)**2
        for s in (-1, 1):
            for j in range(7):
                v = (j+_V)/7
                a = x+s*(b-.24+.24*v)+.09*(_U-.5)
                yield 'hull' if j != 6 else 'red', solid(np.column_stack((a, lift+1.12*v, w-1)))
        inside = b-.285+.24*.10*_V/1.12
        yield 'keel', solid(np.column_stack((x+inside*(2*_U-1), lift+.10*_V, w-1)))
        for j in range(12):
            u = (j+_U)/6-1
            yield 'deck', solid(np.column_stack((x+u*(b-.045-.24*.08*(1-_V)/1.12), lift+1.04+.08*_V, w-1)))
        if 4 <= i < 12:
            yield 'girt', block(x-1.46, x+1.46, .89, 1.04, i-.59, i-.41)
            for s in (-1, 1):
                a = x+1.22*s
                yield 'oak', block(a-.08, a+.08, .10, .89, i-.59, i-.41)
    for b, lift, width in [(-1.1, .4, .5), (15, .32, 1.12)]:
        yield 'hull', solid(np.column_stack((x+(2*_U-1)*(width-.195+.24*_V),
                                             lift+1.12*_V, b+.10*_W)))
    for s in (-1, 1):
        a = x+.16*s
        yield 'oak', cut_stock([a-.06, a+.06], [1.12, y-.05, y+.05, y+.21],
                               [z-.28, z-.05, z+.05, z+.28], lambda i, j, k: j != 1 or k != 1)
    yield 'axle', trimesh.creation.cylinder(.046, segment=[PIVOT+[-.3, 0, 0], PIVOT+[.3, 0, 0]], sections=24)
    yield 'mast', tow_mast(19)
    # Segmented woven hood over the hold. Hoop ribs sit inside the matting.
    for j in range(24):
        t = (j+_U)*pi/24
        for i in range(8):
            a = 7+.5*i
            for role, r, length in [('reed' if j%3 else 'straw', 1.23, .499), ('bamboo', 1.19, .063)]:
                radius = r+.04*_V
                yield role, solid(np.column_stack((x-radius*np.cos(t), 1.12+radius*np.sin(t), a+length*_W)))


def members():
    yield from weave()
    yield from carriageway()
    yield from wharf()
    yield from place(wharf(), 0, 0, 2)
    yield from rails()
    yield from market()
    yield from lighter()
    yield 'canal', block(-18.2, 18.2, -.17, 0, -15.5, 15.5)
