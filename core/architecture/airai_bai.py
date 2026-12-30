"""Bai at Airai, Babeldaob · interpretive late nineteenth-century Palauan hall.

Scale (68 by 20 feet, 40 feet high), period and placement of reliefs after
NRHP 76002195, section 7: https://npgallery.nps.gov/NRHP/GetAsset/NRHP/76002195_text
Not a survey. Frame spacing, joinery and the little maritime scenes are new
studies, not transcriptions of the village's stories. Packed coir, not yarns.
Metres, Y up; Z runs along the ridge. The platform is the datum, not modelled.
"""
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


BENTS = range(-10, 11, 2)
FLOOR, BED, APEX = .64, 3.16, 10.96
PITCH, DEPTH = 3., .14
ZONES = [-DEPTH, -.11, -.08, .08, .11, DEPTH]
COURSE, LAP = .39, .072
GAUGE, LEAF = .078, .132
PALM = ('leaf', 'palm', 'straw', 'palm', 'reed')


def soffit(x):
    return APEX-PITCH*abs(x)


def width(y):
    return (APEX-y)/PITCH


def tie():
    """Blind post sockets, inset carving fields and an eased coir eye at each end."""
    half = np.array([2.21, 2.30, 2.36, 2.56, 2.60, 2.62, 2.70, 2.74])
    xs = np.r_[-half[::-1], half]
    ys = np.array([-.42, -.36, -.30, -.20, -.14, -.06, 0])

    def keep(i, j, k):
        x = abs(xs[i]+xs[i+1])/2
        socket = j < 2 and k == 2 and 2.36 < x < 2.56
        field = x < 2.21 and k in (0, 4) and 1 <= j < 5
        eye = 2.62 < x < 2.70 and j == 3
        return not (socket or field or eye)

    m = cut_stock(xs, ys, ZONES, keep)
    x, y, z = m.vertices.T
    y[(abs(x) >= 2.62) & (abs(x) <= 2.70) & (y == -.14) & (abs(z) == DEPTH)] += .03
    return m.apply_translation([0, BED, 0])


def post():
    return cut_stock([2.30, 2.36, 2.56, 2.60, 2.62], [FLOOR, BED-.42, BED-.36, BED-.30], ZONES,
                     lambda i, j, k: not j or i == 1 and k == 2)


def rafter():
    """The birdsmouth bears horizontally, then returns down the entire end of the tie."""
    xs = [0, 2.60, 2.62, 2.70, 2.74, 3.12]
    m = cut_stock(xs, range(5), ZONES,
                  lambda i, j, k: (i == 4 or j > 0) and not (i == 2 and j == 2))
    x, j, z = m.vertices.T
    low = soffit(x)
    seat = np.where(x <= 2.60, low, np.minimum(BED, low+.42))
    bevel = .03*((abs(z) == DEPTH) & (x >= 2.62) & (x <= 2.70))
    j[:] = np.choose(j.astype(int), [low, seat, seat+.14-bevel, seat+.20, low+.66])
    return m


def coir(x, thickness=.019):
    """Endless octagonal binding. The four diagonal flats turn over the eye bevels."""
    if not .01 <= thickness <= .035:
        raise ValueError('coir gauge')
    rings = []
    for d in [0., thickness]:
        a, b = DEPTH+d, .11+(np.sqrt(2)-1)*d
        rings.append(np.array([(a, b), (b, a), (-b, a), (-a, b),
                               (-a, -b), (-b, -a), (b, -a), (a, -b)]))
    yz = np.vstack(rings)+[BED, 0]
    points = np.column_stack((np.repeat([x-.008, x+.008], 16), np.tile(yz, (2, 1))))
    faces = []
    for i in range(8):
        j = (i+1)%8
        for a, b, c, d in [(i, j, j+16, i+16), (i+8, i+24, j+24, j+8),
                           (i, i+8, j+8, j), (i+16, j+16, j+24, i+24)]:
            faces.extend([(a, b, c), (a, c, d)])
    return trimesh.Trimesh(points, np.array(faces)[:, ::-1], process=False)


def opposite(mesh):
    mesh.vertices[:, ::2] *= -1
    return mesh


def frame():
    yield 'tie', tie()
    for turn in (lambda m: m, opposite):
        yield 'post', turn(post())
        yield 'rafter', turn(rafter())
        for i in range(4):
            yield 'coir' if i%2 else 'fibre', turn(coir(2.66+(i-1.5)*.019))


def gable_board(i):
    """Scribe the ends of a shiplapped board to both rakes, including its returns."""
    lo = BED+i*COURSE
    hi = lo+COURSE
    # In YZ the outer (+Z) lip always hangs below the inner one.
    def edge(y, plain):
        if plain:
            return [(y, -.04), (y, .04)]
        return [(y+LAP/2, -.04), (y+LAP/2, 0), (y-LAP/2, 0), (y-LAP/2, .04)]
    m = extrude_profile(edge(lo, i == 0)+edge(hi, i == 19)[::-1], 2.)
    y, z, s = m.vertices.copy().T
    m.vertices[:] = np.column_stack((s*width(y), y, z))
    if i == 19:  # opposite arrises coincide exactly along the ridge
        m.merge_vertices()
        m.update_faces(m.nondegenerate_faces())
    return m


# Registration on triangles, also used after GLB instancing. Work in the frame
# of one bent, rotating the left joint half a turn to make both heels +X.
def points(t):
    return np.unique(t.reshape(-1, 3), axis=0)


def area_vectors(t):
    return .5*np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])


def match(a, b):
    """Symmetric vertex error without requiring identical face diagonals."""
    p, q = points(a), points(b)
    if not len(p) or len(p) != len(q):
        return np.inf
    d = np.linalg.norm(p[:, None]-q, axis=2)
    return max(d.min(axis=0).max(), d.min(axis=1).max())


def bearing(beam, pillar, leg):
    """Compare complete post shoulders/socket, then the horizontal heel landing."""
    def pocket(t):
        x, y = t[:, :, 0], t[:, :, 1]-BED
        near = ((x > 2.28) & (x < 2.64) & (y > -.44) & (y < -.28)).all(axis=1)
        return t[near & (abs(t[:, :, 2]).min(axis=1) < .13)]

    def landing(t):
        x, y = t[:, :, 0], t[:, :, 1]-BED
        return t[((x > 2.58) & (x < 2.76) & (abs(y) < .02)).all(axis=1)]

    a, b = pocket(beam), pocket(pillar)
    c, d = landing(beam), landing(leg)
    loads = [area_vectors(t)[:, 1].sum() for t in (a, b, c, d)]
    return max(match(a, b), match(c, d)), np.array(loads)*[-1, 1, 1, -1]


def throat(beam, leg):
    """Measured plane ranges of the eight wood flats and common bore interval."""
    rims, limits = [], []
    for sign, timber in [(-1, beam), (1, leg)]:
        p = points(timber)-[0, BED, 0]
        # Isolate each drilled strip, then the far wall. Don't assume that
        # the two eyes were bored in register or even to the same width.
        p = p[(p[:, 0] > 2.61) & (p[:, 0] < 2.72)]
        far = p[abs(sign*p[:, 1]-.20) < .02, 0]
        limits.append([far.min(), far.max()])
        t = timber-[0, BED, 0]
        x, y = t[:, :, 0], t[:, :, 1]
        strip = ((x > 2.61) & (x < 2.72) & (abs(y) < .17)).all(axis=1)
        rims.extend(t[strip & (abs(y).max(axis=1) > .02)])  # exclude the joint bed
    # Keep both extrema. Checking only support maxima misses an overcut
    # mouth when its inner arris still touches the coir.
    rims = np.asarray(rims)
    n = area_vectors(rims)[:, 1:]
    which = np.argmax(n @ NORMALS.T, axis=1)
    offsets = (rims[:, :, 1:]*NORMALS[which, None]).sum(axis=2)
    flats = [offsets[(which == i) & (np.linalg.norm(n, axis=1) > 1e-7)] for i in range(8)]
    return (np.array([(a.min(), a.max()) for a in flats]),
            max(a for a, b in limits), min(b for a, b in limits))


NORMALS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], float)
NORMALS[1::2] /= np.sqrt(2)


def separation(bands):
    spans = sorted((t[:, :, 0].min(), t[:, :, 0].max()) for t in bands)
    return min(b[0]-a[1] for a, b in zip(spans, spans[1:]))


def binding(eye, band):
    """Check *both* edges against each flat, not just the band centreline.

    Independently count turns of the directed inner boundary at the +X rim
    about the web between bores. A closed, slack loop can still wind once.
    """
    support, left, right = eye
    t = band-[0, BED, 0]
    x = t[:, :, 0]
    planes = area_vectors(t)[:, 1:]
    inward = (planes*t[:, :, 1:].mean(axis=1)).sum(axis=1) < -1e-7
    skin = t[inward]
    n = planes[inward]
    which = np.argmax(-n @ NORMALS.T, axis=1)
    if len(set(which)) != 8:
        return np.inf, -np.inf, 0.
    offsets = (skin[:, :, 1:]*NORMALS[which, None]).sum(axis=2)
    error = np.abs(offsets[:, :, None]-support[which, None]).max()
    # Each facet contributes exactly one rim edge; the diagonal never counts.
    rim = abs(skin[:, :, 0]-x.max()) < 1e-6
    edges = rim & np.roll(rim, -1, axis=1)
    u, v = skin[edges][:, 1:], np.roll(skin, -1, axis=1)[edges][:, 1:]
    angle = np.arctan2(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0], (u*v).sum(axis=1))
    return error, min(x.min()-left, right-x.max()), abs(angle.sum())/(2*np.pi)


def lap(lower, upper, height):
    """Opposed step error, weather drop and *buried* vertical contact area."""
    def seam(t):
        patch = t[abs(t[:, :, 1]-height).max(axis=1) < .08]
        return patch[abs(area_vectors(patch)[:, 0]) < 1e-8]
    a, b = seam(lower), seam(upper)
    if len(a) != 6 or len(b) != 6:
        return np.inf, 0., 0.
    p = points(a)
    drop = p[p[:, 2] < -.03, 1].mean()-p[p[:, 2] > .03, 1].mean()
    return match(a, b), drop, area_vectors(a)[:, 2].sum()


def thatch_laps(rows):
    """Verify overlapping *planes*, even where the side seams are staggered.

    Input [course, bundle, face, corner, XYZ], per slope in +X coordinates.
    Each row must tile the same Z interval with a straight head. Then the
    exposed edge of every lap is a piecewise-linear function of Z and its
    plan area follows by trapezoids, without sampling across the roof.
    """
    t = np.asarray(rows)
    x, y, z = t.transpose(4, 0, 1, 2, 3)
    lo, hi = z.min(axis=(2, 3)), z.max(axis=(2, 3))
    order = lo.argsort(axis=1)
    lo, hi = (np.take_along_axis(p, order, axis=1) for p in (lo, hi))
    seams = max(abs(hi[:, :-1]-lo[:, 1:]).max(), np.ptp(lo[:, 0]), np.ptp(hi[:, -1]))
    head = x.min(axis=(2, 3))
    # There are two X extrema on each side of a bundle, at its head and tip.
    ends = np.where(z == z.min(axis=(2, 3), keepdims=True), x, -np.inf).max(axis=(2, 3))
    other = np.where(z == z.max(axis=(2, 3), keepdims=True), x, -np.inf).max(axis=(2, 3))
    dh = head[1:, :1]
    cover = np.minimum(ends[:-1], other[:-1])-dh
    span = np.ptp(z, axis=(2, 3))
    area = ((.5*(ends+other)[:-1]-dh)*span[:-1]).sum()
    # Bound the vertical mismatch by the spread of the plane intercepts
    # across ALL underside & mating top triangles of each course pair.
    ny = np.cross(t[..., 1, :]-t[..., 0, :], t[..., 2, :]-t[..., 0, :])[..., 1]
    intercept = y+(PITCH-LEAF/GAUGE)*x
    pair = np.concatenate([intercept[:-1][ny[:-1] < -1e-7].reshape(len(dh), -1),
                           intercept[1:][ny[1:] > 1e-7].reshape(len(dh), -1)], axis=1)
    return max(seams, np.ptp(head, axis=1).max()), np.ptp(pair, axis=1).max(), cover.min(), area


def roof():
    """Lapped courses of folded palm bundles. Each tail lies ON the next head.

    In coordinates relative to the steep backing plane the rise over one
    gauge equals one leaf thickness. Vary the cut ends, never that slope.
    """
    for i in range(40):
        x = i*GAUGE
        for a, b in zip([-10.58, *BENTS], [*BENTS, 10.58]):
            lath = block(x, x+.048, 0, .15, a, b)
            lath.vertices[:, 1] += .66+soffit(lath.vertices[:, 0])+.048*LEAF/GAUGE*_U*_V
            yield 'lath', lath.copy()
            yield 'lath', opposite(lath)
        for j in range(144):
            # Stagger the side seams. Trim the two verge bundles to length.
            start = j-.5*(i%2)*(j != 0)
            end = j+1-.5*(i%2)*(j != 143)
            z = 21.16*((start+(end-start)*_W)/144-.5)
            n = (i*37+j*43+i*j*3+j*j)%61
            u = _U*(2*GAUGE-.003-.014*n/61-.003*_W)
            y = soffit(x+u)+.81+LEAF*(_V+u/GAUGE)
            tile = solid(np.column_stack((x+u, y, z)))
            colour = PALM[(n+i//3)%5]
            yield colour, tile.copy()
            yield colour, opposite(tile)
    # The first exposed course and cap meet along two slopes.
    edge = APEX+.81+LEAF-.13*(PITCH-LEAF/GAUGE)
    cap = extrude_profile([(-.13, edge), (0, APEX+.81+LEAF), (.13, edge),
                           (.13, 12.03), (.06, 12.192), (-.06, 12.192), (-.13, 12.03)], .295)
    for i in range(72):
        yield 'ridge' if i%3 else 'straw', cap.copy().apply_translation([0, 0, (i-35.5)*.295])


def relief(role, path, z, depth=.012):
    return role, extrude_profile(path, depth).apply_translation([0, 0, z+depth/2])


def disc(role, x, y, radius, z):
    a = np.arange(16)*np.pi/8
    return relief(role, list(zip(x+radius*np.cos(a), y+radius*np.sin(a))), z, .007)


def fish(x, y, size, z, tint, direction):
    body = [(-1, -.45), (-.58, -.10), (-.16, -.39), (.41, -.30), (1, 0),
            (.41, .30), (-.16, .39), (-.58, .10), (-1, .45)]
    yield relief(tint, [(x+size*direction*u, y+size*v) for u, v in body], z)
    yield disc('coal' if tint != 'coal' else 'lime', x+direction*.48*size, y, .108*size, z+.012)
    fin = [(-.36, 0), (.14, -.21), (.04, 0), (.14, .21)]
    yield relief('red' if tint != 'red' else 'lime',
                 [(x+size*direction*u, y+size*v) for u, v in fin], z+.012, .007)


def canoe(x, y, size, z):
    def paint(role, path):
        return relief(role, [(x+size*u, y+size*v) for u, v in path], z)
    yield paint('coal', [(-1, .22), (-.59, .08), (.64, .08), (1, .27), (.67, -.07), (-.66, -.07)])
    yield paint('red', [(-.03, .11), (-.03, .89), (-.71, .15)])
    yield paint('lime', [(.025, .15), (.59, .24), (.025, .84)])
    yield paint('coal', [(-.018, .08), (.018, .08), (.018, .94), (-.018, .94)])
    for j in range(-4, 5):
        yield disc('lime', x+.135*j*size, y, size*.035, z+.012)


def diamonds(x, y, rx, ry, z, colour):
    for a, role in ((1., colour), (.56, 'lime'), (.23, 'red')):
        yield relief(role, [(x-rx*a, y), (x, y-ry*a), (x+rx*a, y), (x, y+ry*a)], z, .006)
        z += .006


def frieze(index):
    """In the 30 mm deep panel of a tie. A different catch in each bay."""
    y = BED-.21
    for j in range(-6, 7):
        if (j+index)%3 == 0:
            yield from diamonds(.333*j, y, .146, .103, .11, 'coal')
        else:
            tint = ('gold', 'lime', 'red')[(index-j)%3]
            yield from fish(.333*j, y, .15, .11, tint, (-1)**index)
    for s in [-1, 1]:
        h = y+.12*s
        yield 'gold', block(-2.19, 2.19, h-.008, h+.008, .11, .12)


def tympanum():
    """A school of fish, sailing canoes, a rising sun and a toothed verge."""
    for i in range(20):
        yield 'gable', gable_board(i)
    for i in (1, 3, 4, 8, 9, 12, 16):
        y = BED+COURSE*i-LAP/2
        w = width(y)-.018
        yield 'coal', block(-w, w, y-.032, y+.032, .04, .068)
        yield 'red', block(-w, w, y-.012, y+.012, .068, .078)
    for i, n in [(0, 17), (8, 11), (16, 3)]:
        y = BED+(i+.5)*COURSE-.018
        for j in range(n):
            yield from diamonds((j-(n-1)/2)*.278, y, .136, .137, .04, 'coal' if j%2 else 'red')
    for j in range(-1, 2):
        yield from canoe(j*1.44, BED+.48, .61, .04)
    for i, n in [(3, 8), (9, 5), (10, 4), (11, 3)]:
        y = BED+(i+.5)*COURSE-.036
        w = (width(y)-.08)/n
        for j in range(n):
            yield from fish((2*j-n+1)*w, y, .94*w, .04, ('red', 'coal', 'lime')[j%3], (-1)**i)
    yield from canoe(0, BED+1.78, 1.25, .04)
    for s in [-1, 1]:
        for i in range(3):
            yield from fish(s*(1.62-.13*i), BED+1.81+.42*i, .26, .04,
                            ('lime', 'coal', 'red')[i], -s)
    h = BED+5.36
    yield disc('red', 0, h, .366, .04)
    yield disc('coal', 0, h, .282, .047)
    yield disc('lime', 0, h, .213, .054)
    for a in np.arange(16)*np.pi/8:
        ray = [(r*np.cos(a+da), h+r*np.sin(a+da)) for da, r in [(-.17, .4), (.17, .4), (0, .593)]]
        yield relief('coal', ray, .04)
    for i in range(3):
        y = BED+6.68+i*.23
        yield from diamonds(0, y, width(y)-.055, .109, .04, 'coal')
    # Striped rake boards follow the front of each principal, not the thatch.
    for s in [-1, 1]:
        # Rebate the back over the protruding bindings.
        barge = cut_stock([0, 2.60, 2.72, 3.12], [0, .66], [.14, .165, .19],
                          lambda i, j, k: i != 1 or k == 1)
        barge.vertices[:, 1] += soffit(barge.vertices[:, 0])
        if s < 0:
            barge.vertices[:, 0] *= -1
            barge.invert()
        yield 'coal', barge
        for role, u, v in [('red', .035, .125), ('lime', .53, .59)]:
            m = block(*sorted([0, 3.12*s]), u, v, .19, .203)
            m.vertices[:, 1] += soffit(m.vertices[:, 0])
            yield role, m
        for i in range(39):
            x = s*(i+.5)*.08
            tooth = [(x+q*s, soffit(x+q*s)+h) for q, h in [(-.035, .49), (0, .16), (.035, .49)]]
            yield relief('gold' if i%2 else 'lime', tooth, .19)


def collars():
    for y in (6.20, 8.54):
        m = block(-1, 1, y, y+.19, -.092, .092)
        m.vertices[:, 0] *= width(m.vertices[:, 1])
        yield 'collar', m
    for s in (-1, 1):
        m = block(-.067, .067, 6.39, 8.54, -.069, .069)
        m.vertices[:, 0] += s*(width(m.vertices[:, 1])-.24)
        yield 'strut', m


def platform():
    for x in (-2.46, -1.23, 0, 1.23, 2.46):
        yield 'runner', block(x-.16, x+.16, 0, .24, -10.36, 10.36)
    for z in np.arange(-10., 10.01, .5):
        yield 'joist', block(-3.05, 3.05, .24, .52, z-.163, z+.163)
    for i in range(32):
        x = (i-16)*6.1/32
        for a, b in zip([-10.36, -6, -2, 2, 6], [-6, -2, 2, 6, 10.36]):
            yield 'plank' if i%3 else 'board', block(x, x+.190, .52, FLOOR, a, b)
    for s in (-1, 1):
        for i in range(3):
            z = (10.54+.36*i)*s
            yield 'step', block(-.86, .86, 0, .16*(3-i), z-.18, z+.18)
        # Horizontal spandrels flank the central door. Leave a high air slot.
        for h in (-1, 1):
            ends = sorted([h*.82, h*2.30])
            yield 'jamb', block(h*.76-.06, h*.76+.06, FLOOR, BED-.42, 10*s-.104, 10*s+.104)
            for i in range(9):
                y = FLOOR+.18*i
                yield 'wall' if i%4 else 'runner', block(*ends, y, y+.18, 10*s-.057, 10*s+.057)
            yield 'rail', block(*ends, y+.18, y+.28, 10*s-.08, 10*s+.08)
        for j, z in enumerate(range(-10, 10, 2)):
            x = s*2.46
            a, b = z+.14, z+1.86
            yield 'rail', block(x-.09, x+.09, BED-.56, BED-.42, a, b)
            if j in (1, 8):
                continue
            for i in range(7):
                y = FLOOR+i*.135
                yield 'wall' if i%3 else 'runner', block(x-.043, x+.043, y, y+.135, a, b)
            yield 'rail', block(x-.084, x+.084, y+.135, y+.245, a, b)


def members():
    yield from platform()
    principal = list(frame())
    for i, z in enumerate(BENTS):
        for role, m in principal:
            yield role, m.copy().apply_translation([0, 0, z])
        if abs(z) < 10:
            for role, m in collars():
                yield role, m.apply_translation([0, 0, z])
        for turn in (lambda m: m, opposite):
            for role, m in frieze(i):
                yield role, turn(m).apply_translation([0, 0, z])
    for role, m in tympanum():
        yield role, m.copy().apply_translation([0, 0, 10])
        yield role, opposite(m).apply_translation([0, 0, -10])
    yield from roof()
