"""Gwoździec · Jewish wooden synagogue, study of the painted cupola of 1731.

Period, tiered tent, animal roundels and wall registers: Handshouse Studio,
https://www.handshouse.org/a-brief-history-of-gwozdziec-synagogue (including
Breier's sections). Not a replica: dimensions, suspension, furnishings, wings
and polychromy are design studies. No imitation inscriptions. Paint is shown
as thin relief; board fixings omitted. Y up, west door +Z, lengths in metres.
"""
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


K = np.sqrt(2.)-1  # half side of the octagon at unit apothem
R = 3.05
LAP = .13
BED, TABLE, TOP = 9.68, 9.82, 9.96
HEEL = 9.59
COLLAR, CAP = 12.20, 12.56
RIDGE, PITCH = 17.62, 1.36  # underside of upper principals
STATIONS = (-.82, 0., .82)
BENTS = (-R, *STATIONS, R)
FLOOR, SPRING = .52, 6.68
# Apothem and elevation of the intrados. Narrow horizontal shelf under the ring.
PROFILE = np.array([(.36, 11.82), (.60, 11.49), (1., 11.035), (1.38, 10.80),
                    (1.88, 10.59), (2.30, 10.25), (2.60, 9.68), (2.76, 9.38),
                    (3.34, 9.38), (3.70, 8.70), (4.05, 8.405), (5.08, 7.945),
                    (5.52, 7.57), (5.82, 7.13), (6., SPRING)])
BREAKS = (0, 4, 6, 9, 11, 14)
RAYS = (-.386, -.128, .128, .386)


def turn(n):
    """Right multiplication of row vectors, +Z toward +X in eighth turns."""
    a = n*np.pi/4
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def copies(pieces, sides):
    mats = [turn(i) for i in sides]
    for role, m in pieces:
        for mat in mats:
            yield role, trimesh.Trimesh(m.vertices @ mat, m.faces.copy(), process=False)


def cutter(centres, radius):
    return sorted(c+d for c in centres for d in (-radius, -.09, .09, radius))


def collar(z):
    """Slide onto the two principals. The outer pair of collars take three rods;
    on the middle three the shoulders bear across, rather than along, the grain.
    """
    across = abs(z) != R
    xs = [-5, *cutter((-R, R) if across else STATIONS, .22), 5]
    zs = [-.22, -.09, .09, .22]
    if across:
        xs = sorted(xs+[x+d for x in (-R, R) for d in (-.048, .048)])
    else:
        zs[2:2] = [-.048, .048]
    holes = (2, 3, 4, 8, 9, 10) if across else (2, 6, 10)
    m = cut_stock(xs, [COLLAR, CAP], zs,
                  lambda i, j, k: not (i in holes and 0 < k < len(zs)-2))
    x, y, _ = m.vertices.T
    ends = abs(x) > 4.9
    x[ends] = np.sign(x[ends])*(RIDGE-y[ends])/PITCH
    return m.apply_translation([0, 0, z])


def octagon(cardinal):
    """Fold both tongues at the arris. The four suspended pieces run UNDER
    the diagonal pieces. Shoulders are square to their own run, not radial.
    """
    h = K*R
    ends = [h-LAP, h, h+LAP]
    xs = [-v for v in ends[::-1]]+(cutter(STATIONS, .21) if cardinal else [])+ends
    zs = [R+t for t in (-.16, -.09, -.048, .048, .09, .16)]

    def keep(i, j, k):
        if (j == 1) == cardinal and min(i, len(xs)-2-i) < 2:
            return False
        return not (cardinal and i in (4, 8, 12) and 1 <= k <= 3)

    m = cut_stock(xs, [BED, TABLE, TOP], zs, keep)
    x, _, z = m.vertices.T
    end = abs(x) >= h-LAP-1e-8
    d = abs(x[end])-h
    fold = np.maximum(0., d)/np.sqrt(2.)
    x[end] = np.sign(x[end])*(K*z[end]+np.minimum(0., d)+fold)
    z[end] -= fold
    return m


def hanger(slope=.13):
    """One-piece headed hanger with a sloping through eye beneath the octagon."""
    ys = [9.48, HEEL, BED, TABLE, TOP, COLLAR, CAP, CAP+.16]
    m = cut_stock([-.22, -.09, .09, .22], ys, [-.09, -.048, .048, .09],
                  lambda i, j, k: j == 6 or i == 1 and not (j == k == 1))
    x, y, _ = m.vertices.T
    y[y == HEEL] -= slope*x[y == HEEL]
    return m


def key(slope=.13):
    """Level wings under the ring, sloping bottom in the eye. Draw toward +X."""
    m = cut_stock([-.21, -.09, .09, .21], [HEEL, BED], [-.048, .048], lambda *p: True)
    x, y, _ = m.vertices.T
    y[y == HEEL] -= slope*x[y == HEEL]
    return m


def rib(ray, piece):
    """Five sawn lengths per ray, bevelled at the breaks. Piece 2 is a yoke
    with a continuous back but an open underside to saddle the ring.
    """
    i, j = BREAKS[piece:piece+2]
    lower = PROFILE[i:j+1]+[0, .04]
    upper = lower+[0, .23]
    if i:
        upper[0, 0] += .10
    if j < len(PROFILE)-1:
        upper[-1, 0] += .10
    if piece == 2:
        lower = [lower[0], lower[1], (R-.16, 9.42), (R-.16, TOP),
                 (R+.16, TOP), (R+.16, 9.42), lower[-2], lower[-1]]
        upper = [upper[0], (2.79, 10.18), (3.39, 10.18), upper[-1]]
    path = [(y, r) for r, y in [*lower, *upper[::-1]]]
    m = extrude_profile(path, 2)
    y, r, side = m.vertices.copy().T
    m.vertices[:] = np.column_stack((ray*r+side*(.018+.012*r), y, r))
    return m


def suspension():
    for z in BENTS:
        yield 'collar', collar(z)
    for n in range(8):
        yield from copies([('ring', octagon(n%2 == 0))], [n])
    for x in STATIONS:
        for role, m in [('hanger', hanger()), ('key', key())]:
            yield from copies([(role, m.apply_translation([x, 0, R]))], range(0, 8, 2))
    for ray in RAYS:
        for i in range(5):
            yield from copies([('yoke' if i == 2 else 'rib', rib(ray, i))], range(8))


# The following gauges take *triangles*, also after flattening GLB instances.
# Windows isolate stock, not acceptance tolerances. Empty faces fail closed.
def patch(t, lo, hi, slack=.012):
    return t[((t >= np.array(lo)-slack) & (t <= np.array(hi)+slack)).all(axis=(1, 2))]


def vectors(t):
    return .5*np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])


def contact(a, b):
    """Symmetric seam error and area of the first surface (ignore diagonals)."""
    p, q = (np.unique(t.reshape(-1, 3), axis=0) for t in (a, b))
    v, w = vectors(a), vectors(b)
    area = np.linalg.norm(v, axis=1).sum()
    if (not len(p) or len(p) != len(q) or len(a) != len(b)
            or abs(area-np.linalg.norm(w, axis=1).sum()) > 2e-6
            or np.linalg.norm(v.sum(axis=0)+w.sum(axis=0)) > 2e-6):
        return np.inf, area
    d = np.linalg.norm(p[:, None]-q, axis=2)
    return max(d.min(axis=0).max(), d.min(axis=1).max()), area


def engagement(beam, rod, wedge, ring):
    """Centred on one rod in the local frame of its side. Gauge even the
    *inside* of the two mortises and the three surfaces of the draw key.
    """
    def mate(a, b, lo, hi):
        return contact(patch(a, lo, hi), patch(b, lo, hi))

    def wings(a, b, y, x, z):
        def pair(t):
            return np.concatenate([patch(t, [l, y, -z], [r, y, z]) for l, r in [(-x, -.09), (.09, x)]])
        return contact(pair(a), pair(b))

    return dict(shoulders=wings(rod, beam, CAP, .22, .09),
                collar=mate(rod, beam, [-.09, COLLAR, -.09], [.09, CAP, .09]),
                slot=mate(rod[np.ptp(rod[:, :, 1], axis=1) > .1], ring, [-.09, BED, -.09], [.09, TOP, .09]),
                wings=wings(wedge, ring, BED, .21, .048),
                eye=mate(rod, wedge, [-.09, HEEL-.024, -.048], [.09, BED, .048]))


def backoff(rod, wedge, pull):
    """Vertical play at both jambs after partial withdrawal. Interpolate the
    underside along each actual arris; only valid while both jambs are spanned.
    Report signed extrema, not an average which hides a backwards taper.
    """
    def bottom(t, width):
        bed = patch(t, [-width, HEEL-.04, -.048], [width, HEEL+.04, .048])
        return np.unique(bed.reshape(-1, 3), axis=0)
    p, q = bottom(rod, .09), bottom(wedge, .21)
    if len(p) != 4 or len(q) != 8:
        raise ValueError('incomplete bed')
    gaps = []
    for s in (-1, 1):
        x, y, _ = p[p[:, 2]*s > 0].T
        u, v, _ = q[q[:, 2]*s > 0].T
        if x.min() < u.min()+pull or x.max() > u.max()+pull:
            raise ValueError('jamb uncovered')
        gaps.extend(np.interp(x, u+pull, v)-y)
    return min(gaps), max(gaps)


def lap(a, b):
    """+X end and the adjoining -X end expressed in the FIRST side's frame."""
    def joint(t):
        d = t[:, :, 0]-K*t[:, :, 2]
        near = (abs(d) < LAP+.014).all(axis=1)
        square = (abs(abs(d)-LAP) < .014).all(axis=1)
        flat = (abs(t[:, :, 1]-TABLE) < .014).all(axis=1)
        return t[near & (square | flat)], vectors(t[near & flat])[:, 1].sum()
    l, seat = joint(a)
    r, _ = joint(b)
    return contact(l, r)[0], seat


def bevel(inner, outer, index):
    r, y = PROFILE[BREAKS[index]]
    return contact(*(patch(t, [-3, y+.04, r], [3, y+.27, r+.10]) for t in (inner, outer)))


def saddle(yoke, ring):
    """Clip the measured octagon top to the convex saddle footprint in plan.
    The outer yokes can straddle a joint: supply all eight ring pieces. Return
    the vertical error bound and actual projected support, not the bounding box.
    """
    seat = patch(yoke, [-2, TOP, R-.16], [2, TOP, R+.16])
    p = np.unique(seat.reshape(-1, 3), axis=0)
    if len(p) != 4 or vectors(seat)[:, 1].sum() >= 0:
        return np.inf, 0.
    candidates = patch(ring, [-5, TOP, -5], [5, TOP, 5])
    t = candidates[((candidates.max(axis=1) >= p.min(axis=0)-.015) &
                    (candidates.min(axis=1) <= p.max(axis=0)+.015)).all(axis=1)]
    if not len(t):
        return np.inf, 0.
    diff = abs(t[:, :, 1, None]-p[:, 1]).max()
    rim = p[:, [0, 2]]
    u, v = (rim-rim.mean(axis=0)).T
    rim = rim[np.arctan2(v, u).argsort()]
    # In XZ an upward-facing triangle winds clockwise.
    polys = t[:, :, [0, 2]]
    for a, b in zip(rim, np.roll(rim, -1, axis=0)):
        dx, dz = b-a
        result = []
        for poly in polys:
            dist = (poly-a) @ [-dz, dx]
            out = []
            for j, q in enumerate(poly):
                if (dist[j] >= 0) != (dist[j-1] >= 0):
                    out.append(q+(poly[j-1]-q)*dist[j]/(dist[j]-dist[j-1]))
                if dist[j] >= 0:
                    out.append(q)
            if len(out) >= 3:
                result.append(np.array(out))
        polys = result
    area = 0.
    for poly in polys:
        x, z = poly.T
        area += (z @ np.roll(x, -1)-x @ np.roll(z, -1))/2
    return diff, area

# Polychrome soffit. Work in developed coordinates (along a side, down a
# slope, paint build-up). The backing planks and every motif are separate.
PAINT = .003
FIELDS = ('azure', 'lake', 'pine', 'indigo', 'cedar', 'azure', 'lake', 'indigo',
          'pine', 'lake', 'indigo', 'azure', 'pine', 'lake')


def paint(role, xy, layer=0):
    return role, extrude_profile(xy, PAINT).apply_translation([0, 0, PAINT*(layer+.5)])


def disc(role, x, h, r, layer=0, n=16):
    a = np.arange(n)*2*np.pi/n
    return paint(role, np.column_stack((x+r*np.cos(a), h+r*np.sin(a))), layer)


def flower(x, h, radius, colour='saffron', layer=0):
    for i in range(8):
        a = i*np.pi/4
        u = radius*np.array([np.cos(a), np.sin(a)])
        v = u[::-1]*[-1, 1]
        yield paint(colour if i%2 else 'ivory',
                    np.array([.24*u, .58*u-.214*v, u, .58*u+.214*v])+[x, h], layer)
    yield disc('coral', x, h, .23*radius, layer, 10)


def roundel(x, h, side):
    yield disc('saffron', x, h, .458, n=32)
    yield disc('ivory', x, h, .423, 1, 32)
    if not side:
        yield disc('lake', x, h, .379, 2, 24)
        yield from flower(x, h, .352, 'leaf', 3)
        return
    # Facing birds. A long, divided tail, ochre comb and dark flight feathers.
    def bird(role, path, level=2):
        return paint(role, [(x+side*u, h+v) for u, v in path], level)
    for dx in (-.08, .06):
        yield bird('cedar', [(dx, .081), (dx+.018, .081), (dx+.02, .248),
                            (dx+.09, .26), (dx, .26)])
    yield bird('pine', [(-.13, .08), (-.34, .21), (-.20, .15), (-.246, .27), (.02, .03)])
    yield bird('coral', [(-.29, -.073), (-.104, -.025), (.062, -.08), (.084, -.205),
                         (.14, -.262), (.214, -.206), (.177, -.12), (.221, .008),
                         (.168, .109), (.04, .148), (-.125, .112)], 3)
    yield bird('indigo', [(-.204, -.036), (-.013, .004), (.069, -.017), (.116, .036),
                          (.059, .093), (-.094, .069)], 4)
    yield bird('saffron', [(.20, -.213), (.301, -.192), (.20, -.17)], 3)
    yield bird('lake', [(.124, -.24), (.04, -.32), (.119, -.30), (.154, -.361), (.168, -.244)], 4)
    yield disc('indigo', x+.157*side, h-.20, .017, 4, 8)
    for j in range(3):
        yield disc('saffron', x+(-.073+j*.063)*side, h+.037, .012, 5, 8)


def pattern(i, length, radius, slope):
    def stripe(lo, hi, role):
        w, v = K*(radius+slope*np.array([lo, hi]))-.006
        return paint(role, [(-w, lo), (w, lo), (v, hi), (-v, hi)])
    yield stripe(0., .027, 'saffron')
    yield stripe(length-.047, length, 'ivory')
    h = .49*length
    span = K*(radius+slope*h)
    if i == 10:
        for side in (-1, 0, 1):
            yield from roundel(-side*1.16, h, side)
        for x in (-1.75, -.58, .58, 1.75):
            yield from flower(x, h, .105, 'leaf')
        for side in (-1, 1):
            for j in range(12):
                x = (j-5.5)*.265
                yield paint('leaf', [(x-.10, h+side*.46), (x, h+side*.39), (x+.10, h+side*.46)])
    elif i in (1, 4, 7, 8, 12):
        count = max(1, int(2*span/length))
        for j in range(count):
            x = (2*j+1-count)*span/count
            yield from flower(x, h, min(.365*length, .35*radius/count), 'leaf' if j%2 else 'saffron')
    else:
        count = max(1, round(span/.143))
        for j in range(count):
            x = (2*j+1-count)*span/count
            w, v = .89*span/count, .34*length
            yield paint('saffron' if j%2 else 'leaf', [(x-w, h), (x, h-v), (x+w, h), (x, h+v)])
            yield disc('indigo' if j%2 else 'ivory', x, h, min(w, v)*.42, 1, 8)


def gores():
    for i, ((r, y), (end, low)) in enumerate(zip(PROFILE, PROFILE[1:])):
        length = np.hypot(end-r, low-y)
        n = round(K*(end+r)/.18)
        for j in range(n):
            z = r+_W*(end-r)
            x = K*z*(2*(j+_U)/n-1)
            yield FIELDS[i], solid(np.column_stack((x, y+_W*(low-y)+.04*_V, z)))
        for role, m in pattern(i, length, r, (end-r)/length):
            x, h, d = m.vertices.copy().T
            m.vertices[:] = np.column_stack((x, y+h*(low-y)/length-d, r+h*(end-r)/length))
            yield role, m


def pendentive():
    # Four triangular fields bring the square springing to an octagon.
    apex = 6*np.sqrt(2)
    cap = extrude_profile([(-6*K, 6), (6*K, 6), (0, apex)], .04)
    cap.vertices[:] = cap.vertices[:, [0, 2, 1]]*[1, -1, 1]+[0, SPRING+.02, 0]
    yield 'pine', cap
    for role, m in [disc('ivory', 0, 6.93, .82, n=32), disc('lake', 0, 6.93, .77, 1, 32),
                    *flower(0, 6.93, .716, 'saffron', 2), *flower(-1.46, 6.39, .358),
                    *flower(1.46, 6.39, .358), *flower(0, 8.01, .28)]:
        m.vertices[:] = m.vertices[:, [0, 2, 1]]*[1, -1, 1]+[0, SPRING, 0]
        yield role, m


def vault():
    yield from copies(gores(), range(8))
    yield from copies(pendentive(), range(1, 8, 2))
    r, y = PROFILE[0]
    crown = extrude_profile([(np.array([K*r, 0, r]) @ turn(i))[[0, 2]] for i in range(8)], .27)
    crown.vertices[:] = crown.vertices[:, [0, 2, 1]]*[1, -1, 1]+[0, y+.135, 0]
    yield 'lake', crown
    for role, m in flower(0, 0, .35):
        m.vertices[:] = m.vertices[:, [0, 2, 1]]*[1, -1, 1]+[0, y, 0]
        yield role, m


# The two roof stages are independent of the painted tent. Upper principal
# pairs support the pierced collars. Below, jack rafters fan out to the hips.
SHINGLES = ('smoke', 'slate', 'silver', 'ash', 'slate', 'smoke', 'ash')
PLATE = RIDGE-PITCH*4.52
LOW = 7.52+(6.24-4.52)*1.32


def tiles(start, y, pitch, gauge, rows, count, half_span):
    """A null span clips the ends to the hips. Each course climbs one shingle
    thickness relative to its lath, so its tail lies on the following course.
    """
    for i in range(rows):
        z0 = start+i*gauge
        w = half_span or z0
        k = count if half_span else round(2*w/.16)
        lath = block(-1, 1, 0, .09, z0, z0+.055)
        x, h, z = lath.vertices.T
        x *= half_span or z
        h += y-pitch*(z-start)+.035*(z-z0)*_V/gauge
        yield 'lath', lath
        for j in range(k):
            n = (j*j+17*j+31*i+3*i*j)%73
            u = (1.83-.11*n/72-.022*_U)*gauge*_W
            z = z0+u
            x = j+_U-.5*(i%2)*((j+_U > 0) & (j+_U < k))
            x = (2*x/k-1)*(half_span or z)
            h = y+.09-pitch*(z-start)+.035*(u/gauge+_V)
            yield SHINGLES[n%len(SHINGLES)], solid(np.column_stack((x, h, z)))


def skirt():
    for i in range(19):
        r = block(-1, 1, 0, .29, 4.52, 7.)
        x, y, z = r.vertices.T
        x[:] = (2*(i+.37+x*.13)/19-1)*z
        y += LOW-1.32*(z-4.52)
        yield 'jack', r
    yield 'fascia', block(-7, 7, 6.43, 6.81, 7, 7.07)
    yield from tiles(4.52, LOW+.29, 1.32, .124, 20, None, None)
    # A short boarded storey between the two projecting drips.
    for i in range(9):
        x = (i-4)*1.09
        yield 'stud', block(x-.086, x+.086, LOW, PLATE-.25, 4.33, 4.52)
        if i == 8:
            break
        for j in range(6):
            u = x+.086+.153*j
            yield 'log' if j%3 else 'fir', block(u, u+.153, LOW, PLATE-.25, 4.40, 4.48)
    for y in [LOW+.38, PLATE-.25]:
        m = block(-1, 1, y, y+.13, 4.52, 4.61)
        m.vertices[:, 0] *= m.vertices[:, 2]
        yield 'belt', m
    m = block(-1, 1, PLATE-.25, PLATE, 4.26, 4.52)
    m.vertices[:, 0] *= m.vertices[:, 2]
    yield 'plate', m


def roof_frame():
    for z in sorted([*BENTS, -4.35, -3.75, -2.30, -1.56, 1.56, 2.30, 3.75, 4.35]):
        d = .22 if z in BENTS else .088
        for s in (-1, 1):
            m = block(*sorted((0., s*5.24)), 0, .34, z-d, z+d)
            m.vertices[:, 1] += RIDGE-PITCH*abs(m.vertices[:, 0])
            yield 'principal' if z in BENTS else 'rafter', m
        a = block(-1, 1, 14.69, 14.91, z-.087, z+.087)
        a.vertices[:, 0] *= (RIDGE-a.vertices[:, 1])/PITCH
        yield 'straining', a
        if z in BENTS:
            yield 'queen', block(-.12, .12, CAP, 14.69, z-.12, z+.12)
            for s in (-1, 1):
                b = block(-.102, .102, CAP, 14.69, z-.097, z+.097)
                b.vertices[:, 0] += s*(2.52-1.35*_V)
                yield 'strut', b
    for s in (-1, 1):
        x = s*5.28
        yield 'fascia', block(x-.04, x+.04, 10.31, 10.91, -5.04, 5.04)
    yield from copies(tiles(0, RIDGE+.34, PITCH, .131, 40, 64, 5.04), [2, 6])
    for j in range(42):
        piece = extrude_profile([(-.142, -.155), (0, 0), (.142, -.155), (.142, .026),
                                 (.044, .159), (-.044, .159), (-.142, .026)], .24)
        yield 'ridge', piece.apply_translation([0, RIDGE+.465, (j-20.5)*.24])


def gable():
    # Board ends follow the rake; cover battens and openwork in front of it.
    for j in range(48):
        x = (j-24)*4.52/24
        panel = block(x, x+4.52/24, PLATE, RIDGE, 4.46, 4.55)
        panel.vertices[:, 1] -= _V*PITCH*abs(panel.vertices[:, 0])
        if j in (0, 47):
            panel.merge_vertices()
            panel.update_faces(panel.nondegenerate_faces())
        yield 'fir' if j%4 else 'log', panel
        if j:
            yield 'stud', block(x-.025, x+.025, PLATE, RIDGE-PITCH*(abs(x)+.025), 4.55, 4.59)
    for s in (-1, 1):
        for depth, role, offset in [(.333, 'barge', 0), (.088, 'belt', .333)]:
            face = block(*sorted((0, s*5.28)), offset, offset+depth, 4.95, 5.04)
            face.vertices[:, 1] += RIDGE-PITCH*abs(face.vertices[:, 0])
            yield role, face
        for i in range(23):
            face = extrude_profile([(0, 0), (.163, 0), (.082, -.21)], .07)
            face.vertices[:, 0] += .24+i*.216
            face.vertices[:, 1] += RIDGE-PITCH*face.vertices[:, 0]
            if s < 0:
                face.vertices[:, 0] *= -1
                face.invert()
            yield 'barge', face.apply_translation([0, 0, 4.996])
    yield 'belt', block(-3.79, 3.79, 12.22, 12.39, 4.59, 4.69)
    yield 'barge', block(-.097, .097, 12.39, 17.48, 4.59, 4.69)
    for i in range(13):
        a = np.pi*(i+.75)/13.5
        end = 4.86/(np.sin(a)+PITCH*abs(np.cos(a)))
        ray = block(-.049, .049, .81, end, 4.69, 4.78)
        x, y, _ = ray.vertices.T.copy()
        ray.vertices[:, 0] = np.sin(a)*x+np.cos(a)*y
        ray.vertices[:, 1] = 12.39+np.sin(a)*y-np.cos(a)*x
        yield 'belt', ray
    for j, role in enumerate(('barge', 'fir', 'barge')):
        a = np.linspace(0, np.pi, 17)
        r = .82-j*.193
        yield role, extrude_profile(list(zip(r*np.cos(a), 12.39+r*np.sin(a))), .095).apply_translation([0, 0, 4.74+.095*j])
    yield 'crest', block(-.057, .057, 17.49, 18.67, 4.80, 4.92)
    for i in range(3):
        s = .147-i*.026
        y = 18.26+.146*i
        yield 'belt', block(-s, s, y, y+.069, 4.86-s, 4.86+s)


def wall(side):
    """Alternating half-depth corner locks are integral to the hewn courses."""
    for i in range(25):
        y = FLOOR+.28*i
        if 13 <= i < 20 and side:
            spans = [(-6.46, -4.21), (-2.05, 2.05), (4.21, 6.46)]
        elif not side and i < 9:
            spans = [(-6.46, -.86), (.86, 6.46)]
        else:
            spans = [(-6.46, 6.46)]
        for lo, hi in spans:
            xs = sorted([lo, hi]+[x for x in (-6.24, -6., 6., 6.24) if lo < x < hi])
            m = cut_stock(xs, [y, y+.14, y+.28], [6, 6.24],
                          lambda j, k, _: abs(xs[j]+xs[j+1]) != 12.24 or k == (side+i)%2)
            yield 'fir' if i%3 else 'log', m
    if side:
        for x in (-3.13, 3.13):
            for y in (4.16, 6.01):
                yield 'beam', block(x-1.08, x+1.08, y, y+.11, 5.92, 6.35)
            for d in (-1.02, 0, 1.02):
                yield 'beam', block(x+d-.06, x+d+.06, 4.27, 6.01, 5.95, 6.31)
            for a in (x-.51, x+.51):
                yield 'pane', block(a-.45, a+.45, 4.27, 6.01, 6.104, 6.13)
                for z in (6.062, 6.151):
                    for d in (-.15, .15):
                        yield 'sash', block(a+d-.019, a+d+.019, 4.27, 6.01, z, z+.021)
                    for d in range(1, 6):
                        y = 4.27+.29*d
                        yield 'sash', block(a-.45, a+.45, y-.019, y+.019, z-.021, z)
    if side in (2, 3):
        for x in (-5.03, -1.78, 1.78, 5.03):
            yield 'stud', block(x-.105, x+.105, FLOOR, 7.26, 6.24, 6.42)
    # Distemper frames; leave the light fields blank.
    for j in range(-3, 4):
        if not j and side in (0, 2):
            continue
        x = j*1.61
        yield 'pine', block(x-.804, x+.804, 1.43, 4.15, 5.971, 6.)
        yield 'ivory', block(x-.564, x+.564, 1.89, 3.37, 5.947, 5.971)
        for d in (-.66, .66):
            yield 'lake', block(x+d-.065, x+d+.065, 1.65, 3.64, 5.891, 5.971)
            for h in (1.54, 3.61):
                yield 'saffron', block(x+d-.098, x+d+.098, h, h+.114, 5.857, 5.971)
        for role, m in flower(x, 3.766, .326):
            m.vertices[:, ::2] *= -1
            yield role, m.apply_translation([0, 0, 5.971])
    for y in (1.28, 6.47):
        m = block(-1, 1, y, y+.15, 5.84, 6.)
        m.vertices[:, 0] *= m.vertices[:, 2]
        yield 'lake', m
    for u in (-3.42, 3.42):
        for d in (-1.28, 1.28):
            yield 'stud', block(u+d-.08, u+d+.08, FLOOR, .92, 5.26, 5.67)
        yield 'bench', block(u-1.53, u+1.53, .92, 1., 5.22, 5.72)
        yield 'bench', block(u-1.53, u+1.53, 1., 1.46, 5.61, 5.72)


def vestibule(west):
    # Lower lean-tos do not hide the paired high lights of the prayer hall.
    pitch = .56 if west else .202
    height = 3.05+3.60*pitch
    for j in range(11):
        x = 1.2*(j-5)
        if j != 5:
            yield 'stud', block(x-.086, x+.086, FLOOR, 2.85, 9.67, 9.84)
        r = block(x-.07, x+.07, 0., .18, 6.24, 10.27)
        r.vertices[:, 1] += height-pitch*(r.vertices[:, 2]-6.24)
        yield 'rafter', r
        if j in (10, 4, 5):
            continue
        for i in range(10):
            y = FLOOR+.233*i
            if j in (1, 3, 6, 8) and 4 <= i <= 8:
                if i == 4:
                    yield 'pane', block(x+.086, x+1.114, y, y+1.165, 9.745, 9.76)
                    for d in (.34, .6, .86):
                        yield 'sash', block(x+d-.023, x+d+.023, y, y+1.165, 9.76, 9.805)
                    for k in range(1, 4):
                        h = y+.29*k
                        yield 'sash', block(x+.086, x+1.114, h-.023, h+.023, 9.805, 9.83)
                continue
            yield 'fir' if i%3 else 'log', block(x+.086, x+1.114, y, y+.233, 9.70, 9.82)
    yield 'beam', block(-6.10, 6.10, 2.85, 3.05, 9.67, 9.84)
    for s in (-1, 1):
        for i in range(18):
            z = 6.25+i*.19
            m = block(*sorted([s*5.94, s*6.08]), FLOOR, height, z, z+.19)
            m.vertices[:, 1] -= pitch*(m.vertices[:, 2]-6.24)*_V
            yield 'log' if i%4 else 'fir', m
        for i in range(3):
            x = s*(1.0-.16*i)
            yield 'brace', block(x-.084, x+.084, FLOOR, FLOOR+1.62+i*.20, 9.84, 10.02)
    yield from tiles(6.24, height+.18, pitch, .2015, 20, 75, 6.22)
    y = 3.05-.43*pitch
    yield 'fascia', block(-6.22, 6.22, y-.1, y+.18, 10.27, 10.35)
    for i in range(4):
        z = 9.84+.335*i
        yield 'tread', block(-1.114, 1.114, 0., FLOOR*(4-i)/4, z, z+.335)
    for i in range(48):
        x = (i-24)*.25
        yield 'plank', block(x, x+.249, .36, FLOOR, 6.24, 9.84)
    for z in (6.49, 7.96, 9.64):
        yield 'runner', block(-6.10, 6.10, 0, .36, z-.2, z+.2)


def bimah_side():
    # Miter each moulding on the same eight radial planes as the vault.
    for y, height, r, w, role in [(.52, .34, 1.24, .25, 'cedar'), (.86, .1, 1.31, .32, 'beam'),
                                  (.96, .12, 1.28, .17, 'lake'), (1.78, .086, 1.28, .16, 'saffron'),
                                  (3.62, .188, 1.31, .24, 'lake'), (3.808, .07, 1.38, .35, 'saffron')]:
        m = block(-K, K, y, y+height, r-w, r)
        m.vertices[:, 0] *= m.vertices[:, 2]
        yield role, m
    x, z = K*1.20, 1.20
    yield 'carved', block(x-.08, x+.08, 1.864, 3.62, z-.08, z+.08)
    for y in (1.864, 2.03, 3.34, 3.51):
        yield 'saffron', block(x-.118, x+.118, y, y+.095, z-.118, z+.118)
    for i in range(-2, 3):
        x = i*.18
        yield 'carved', block(x-.027, x+.027, 1.08, 1.78, 1.163, 1.237)
        yield 'pine', block(x-.05, x+.05, 1.31, 1.55, 1.144, 1.256)
    arch = extrude_profile([(-.414, 3.62), (-.414, 3.12), (-.317, 3.30), (-.24, 3.391),
                            (0, 3.478), (.24, 3.391), (.317, 3.30), (.414, 3.12), (.414, 3.62)], .085)
    yield 'carved', arch.apply_translation([0, 0, 1.20])
    crown = extrude_profile([(-.49, 3.878), (-.325, 4.21), (-.18, 4.16), (0., 4.44),
                             (.18, 4.16), (.325, 4.21), (.49, 3.878)], .101)
    yield 'pine', crown.apply_translation([0, 0, 1.20])
    for role, m in flower(0, 4.079, .171):
        yield role, m.apply_translation([0, 0, 1.2505])


def furnishings():
    sides = list(bimah_side())
    yield from copies(sides, range(1, 8))
    for j, piece in enumerate(sides):
        if j not in (2, 3) and not 11 <= j < 21:
            yield piece
    m = extrude_profile([(np.array([K*.99, 0, .99]) @ turn(i))[[0, 2]] for i in range(8)], .44)
    m.vertices[:] = m.vertices[:, [0, 2, 1]]*[1, -1, 1]+[0, .74, 0]
    yield 'plank', m
    for i in range(3):
        yield 'tread', block(-.426, .426, FLOOR, .85-.11*i, 1.31+.28*i, 1.59+.28*i)
    # Eastern ark with stepped entablature and a pierced silhouette.
    yield 'cedar', block(-1.22, 1.22, FLOOR, 4.65, -5.84, -5.35)
    for i in range(2):
        yield 'lake', block(-.756+.756*i, .756*i, 1.43, 4.45, -5.35, -5.28)
    for s in (-1, 1):
        for x in (.845, 1.10, 1.37):
            x *= s
            yield 'carved', block(x-.086, x+.086, 1.38, 4.53, -5.35, -5.128)
            for j in range(8):
                h = 1.61+j*.365
                yield 'saffron', block(x-.111, x+.111, h, h+.07, -5.35, -5.08)
    for h in (1.17, 4.53):
        for j in range(3):
            w = 1.49+.052*j
            yield 'saffron' if j%2 else 'pine', block(-w, w, h+j*.07, h+(j+1)*.07, -5.35, -5.04)
    for i in range(-3, 4):
        x, h = i*.37, 6.19-.311*abs(i)
        yield 'lake', block(x-.168, x+.168, 4.74, h, -5.35, -5.18)
        yield 'saffron', block(x-.18, x+.18, h, h+.14, -5.38, -5.14)
        for role, m in flower(x, h-.224, .161):
            yield role, m.apply_translation([0, 0, -5.18])
    for role, m in flower(0., 3.36, .66):
        yield role, m.apply_translation([0, 0, -5.28])


def members():
    for i in range(9):
        z = (i-4)*1.51
        yield 'runner', block(-6.24, 6.24, 0., .36, z-.20, z+.20)
    for i in range(52):
        x = (i-26)*.24
        for j in range(2):
            yield 'plank' if i%3 else 'board', block(x, x+.239, .36, FLOOR, 6.24*(j-1), 6.24*j)
    for i in range(4):
        yield from copies(wall(i), [2*i])
    yield from vestibule(True)
    yield from copies(vestibule(False), [2])
    yield from furnishings()
    yield from suspension()
    yield from vault()
    yield from copies(skirt(), range(0, 8, 2))
    yield from roof_frame()
    yield from copies(gable(), [0, 4])
