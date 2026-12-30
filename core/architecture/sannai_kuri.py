"""Sannai Maruyama, Aomori · late Middle Jōmon chestnut study (Y up, m).

Sannai Maruyama Jomon Culture Center, features 11–12 and 13:
https://sannaimaruyama.pref.aomori.jp/english/about/remains-structures/
https://sannaimaruyama.pref.aomori.jp/english/about/remains-dwellings/
Two rows of three chestnut bases (~1 m diameter, 4.2 m centres, pits ~2 m
deep) are archaeological. Three open stages follow the *modern* display;
the 32 by 9.8 m dwelling refers to a different find, not the same date.
A juxtaposition, NOT a site plan. All superstructures, joints, wrapping,
access, furnishings and roof forms conjectural. Bands model packed fibre,
not individual cords, knots, tension or a capacity calculation.
"""
from math import cos, pi, sin

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .canandaigua_elm import roundwood, shell
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


GRID = 4.2
ROWS = (-2.1, 2.1)
AXES = (-GRID, 0., GRID)
LEVELS = (4.2, 8.4, 12.6)
SIGNS = (-1, 1)
H = .46                  # depth of continuous split ledger
CROWN = .10              # dressed split face above ledger top
THROAT = .32             # half web left between the two housings
SEATS = [(z, s) for z in ROWS for s in SIGNS]
BANDS = tuple(-H/2+s*d for s in SIGNS for d in (.30, .37, .44))
SLABS = tuple(c+(i-5.5)*.26 for c in ROWS for i in range(12))


def trunk():
    """Three pairs of opposed gains, cut to a chord, not a square post."""
    zs = [.112, .226, THROAT, .395, .454, .487, .50]
    ys = [-2., 0.]
    for y in LEVELS:
        ys.extend([y-CROWN-H, y-CROWN])
    ys.extend([14.41, 14.61])
    m = cut_stock([-1., 0., 1.], ys, [-z for z in reversed(zs)]+[0., *zs],
                  lambda i, j, k: j not in (2, 4, 6) or 4 <= k < 10)
    x, y, z = m.vertices.T
    x *= np.sqrt(.503**2-z*z)
    x[y > 14.5] *= .71
    z[y > 14.5] *= .71
    return m


def ledger():
    """Flat to the core, two broad lands and two eased outer arrises."""
    yz = [(-H, THROAT), (-H, .51), (-H+.042, .544), (-H+.13, .58),
          (-.13, .58), (-.042, .544), (0., .51), (0., THROAT)]
    m = extrude_profile(yz, 10.64)
    m.vertices[:] = m.vertices[:, [2, 0, 1]]
    return m


def jaw():
    # The retainer projects both above and below the ledger. Neither loop
    # must pass through the wood or rely on friction at a single tangent.
    p = [(-.12, .58), (.12, .58), (.12, .665), (.078, .707), (-.078, .707), (-.12, .665)]
    m = extrude_profile(p, 1.06)
    m.vertices[:] = m.vertices[:, [0, 2, 1]]*[1, -1, 1]-[0, H/2, 0]
    return m


def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def hull(cloud):
    """CCW section of a taut cinch, in X,Z."""
    pts = np.unique(cloud, axis=0)
    chains = []
    for seq in (pts, pts[::-1]):
        path = []
        for p in seq:
            while len(path) > 1 and cross(path[-1]-path[-2], p-path[-1]) <= 1e-10:
                path.pop()
            path.append(p)
        chains.extend(path[:-1])
    return np.array(chains)


def turn(thickness=.023):
    """Mitred offset: the same true thickness on flats AND free spans."""
    if not .012 <= thickness <= .035:
        raise ValueError('packed fibre thickness')
    p = trunk().vertices
    q = jaw().vertices[:, ::2]
    loop = hull(np.vstack([p[p[:, 1] == 0, ::2], q, -q]))
    edge = np.roll(loop, -1, axis=0)-loop
    n = trimesh.unitize(edge[:, ::-1]*[1, -1])
    prev = np.roll(n, 1, axis=0)
    outer = loop+thickness*(prev+n)/(1+(prev*n).sum(axis=1, keepdims=True))
    return shell([[(x, -.029, z), (u, -.029, v), (u, .029, v), (x, .029, z)]
                  for (x, z), (u, v) in zip(loop, outer)], closed=True)


def puncheon(end=2.92):
    """Cleft roundwood, flat up; four separate stopped cuts across the belly."""
    xs = [-.107, -.078, -.04, 0., .04, .078, .107]
    zs = [-2.92]
    for z, s in SEATS:
        zs.extend(sorted([z+s*d for d in (.317, .552)]))
    zs.append(end)
    m = cut_stock(xs, [-1., 0., CROWN], zs, lambda i, j, k: j or not k%2)
    x, y, _ = m.vertices.T
    belly = y < 0
    y[belly] = np.interp(abs(x[belly]), xs[3:], [-.042, -.038, -.027, -.016])
    x[y > 0] *= .127/.107
    return m


def ladder():
    """A notched climbing log. The back rakes away from the stage edge."""
    run = .115
    path = [(0., 2.92+14*run), (GRID-.06, 2.92), (GRID, 2.92),
            (GRID, 2.78), (GRID+.086, 2.78), (GRID+.086, 3.17)]
    for j in range(14):
        z = 2.92+.25+j*run
        if j:
            path.append((GRID-j*.30, z))
        path.append((GRID-(j+1)*.30, z))
    m = extrude_profile(path, .38)
    m.vertices[:] = m.vertices[:, [2, 0, 1]]
    return m


def stages():
    stem, beam, bar, band = trunk(), ledger(), jaw(), turn()
    normal, toe = puncheon(), puncheon(4.91)
    for x in AXES:
        for z in ROWS:
            yield 'kuri', stem.copy().apply_translation([x, 0, z])
    for level, y in enumerate(LEVELS):
        h = y-CROWN
        for z, s in SEATS:
            yield 'ledger', beam.copy().apply_scale([s, 1, s]).apply_translation([0, h, z])
        for x in AXES:
            for z in ROWS:
                for s in SIGNS:
                    yield 'jaw', bar.copy().apply_scale([s, 1, s]).apply_translation([x, h, z])
                for d in BANDS:
                    yield 'cinch', band.copy().apply_translation([x, h+d, z])
        # Alternate ladder landings. Only the two logs receiving the next
        # ladder extend right out to its foot. Keep the central crossover.
        climb = ROWS[level%2]
        for x in SLABS:
            board = toe if level < 2 and abs(x+climb) < .20 else normal
            yield 'split', board.copy().apply_translation([x, h, 0])
        yield 'climb', ladder().apply_translation([climb, y-GRID, 0])
        for z in (-1.08, 1.08):
            yield 'runner', block(-1.04, 1.04, y, y+.085, z-.09, z+.09)
        for i in range(8):
            x = (i-4)*.26
            yield 'walk', block(x, x+.253, y+.085, y+.161, -1.28, 1.28)


# Geometry gauges. Inputs are triangles, in a joint frame at ledger top,
# also after instancing and float32 round-trip. Windows only *select* faces.
def vectors(t):
    return np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])


def flat(t, y, sign):
    return t[(abs(t[:, :, 1]-y).max(axis=1) < .013) & (sign*vectors(t)[:, 1] > 1e-9)]


def housing(post, beam, bar):
    """One +Z joint. Test both table surfaces, chord, pinch and end reserve."""
    lands, errors, ends = [], [], []
    for y, s in [(-H, 1), (0., -1)]:
        p = flat(post, y, s)
        p = p[p[:, :, 2].min(axis=1) > .28]
        t = flat(beam, y, -s).reshape(-1, 3)
        if not len(p) or not len(t):
            raise ValueError('missing ledger land')
        lands.append(s*vectors(p)[:, 1].sum()/2)
        a, b = p.min(axis=(0, 1)), p.max(axis=(0, 1))
        ends.extend([a[0]-t[:, 0].min(), t[:, 0].max()-b[0]])
        errors.extend([abs(t[:, 1]-a[1]).max(), abs(t[:, 1]-b[1]).max(),
                       abs(a[2]-t[:, 2].min()), b[2]-t[:, 2].max()])
    f = bar[abs(bar[:, :, 2]-.58).max(axis=1) < .018]
    g = beam[abs(beam[:, :, 2]-.58).max(axis=1) < .018]
    if not len(f) or not len(g):
        raise ValueError('missing pressure face')
    errors.append(np.ptp(np.r_[f[:, :, 2], g[:, :, 2]]))
    return max(errors), min(lands), min(ends)


def rim(t, y):
    """Section all edges, including those on sloping or triangulated faces."""
    a = np.unique(t.reshape(-1, 3), axis=0)
    cut = a[abs(a[:, 1]-y) < 1e-8, ::2]
    u, v = t.reshape(-1, 3), np.roll(t, 1, axis=1).reshape(-1, 3)
    take = (u[:, 1] < y) & (v[:, 1] > y)
    u, v = u[take], v[take]
    return np.vstack([cut, (u+(v-u)*((y-u[:, 1:2])/(v[:, 1:2]-u[:, 1:2])))[:, ::2]])


def binding(post, bars, strap):
    """Support-line residual over both rims; unsupported bridges are taut too.

    Each inward edge must support the actual section of the wood. Separately
    check wrap number, developed inside length and vertical capture: even an
    unchanged loop can run off the end of a jaw.
    """
    lo, hi = strap[:, :, 1].min(), strap[:, :, 1].max()
    capture = min(min(lo-b[:, :, 1].min(), b[:, :, 1].max()-hi) for b in bars)
    n = vectors(strap)[:, ::2]
    inner = strap[(n*strap[:, :, ::2].mean(axis=1)).sum(axis=1) < -1e-7]
    error, lengths, winds = [], [], []
    for h in (lo, hi):
        cut = np.vstack([rim(m, h) for m in (post, *bars)])
        mask = abs(inner[:, :, 1]-h) < 1e-6
        take = mask & np.roll(mask, -1, axis=1)
        a = inner[take][:, ::2]
        b = np.roll(inner, -1, axis=1)[take][:, ::2]
        if not len(a) or not len(cut):
            raise ValueError('open rim')
        d = b-a
        unit = trimesh.unitize(d[:, ::-1]*[1, -1])
        normal = unit*np.sign((a*unit).sum(axis=1, keepdims=True))
        error.append(abs((normal*a).sum(axis=1)-(normal @ cut.T).max(axis=1)).max())
        lengths.append(np.linalg.norm(d, axis=1).sum())
        winds.append(abs(np.arctan2(cross(a, b), (a*b).sum(axis=1)).sum())/(2*pi))
    return max(error), min(lengths), min(winds), capture


def clip(p, distance):
    """Clip an ordered convex polygon at signed distance >= 0, carrying gap."""
    if distance.min() >= 0:
        return p
    out = []
    for i, d in enumerate(distance):
        a = distance[i-1]
        if (a >= 0) != (d >= 0):
            out.append(p[i-1]+(p[i]-p[i-1])*(a/(a-d)))
        if d >= 0:
            out.append(p[i])
    return np.array(out)


def area(p):
    if len(p) < 3:
        return 0.
    return abs(cross(p[:, :2], np.roll(p[:, :2], -1, axis=0)).sum())/2


def bedding(log, beams, gauge=.0005):
    """Integrate exact plan area in a feeler band, not sampled gap at corners.

    On each triangle pair the vertical gap is affine. Clip first at all
    three projected edges of the opposing ledger triangle, then at BOTH
    feeler planes. This works even when the triangulations are unrelated.
    """
    pads = flat(log, 0, -1)
    out = []
    for beam in beams:
        worst = total = fit = 0.
        for face in flat(beam, 0., 1):
            # A +Y normal projects clockwise onto X,Z.
            plane = vectors(face[None])[0]
            q = face[:, ::2]
            edges = np.roll(q, -1, axis=0)-q
            overlap = ((pads[:, :, 2].max(axis=1) > q[:, 1].min()) &
                       (pads[:, :, 2].min(axis=1) < q[:, 1].max()))
            for tri in pads[overlap]:
                p = np.column_stack((tri[:, ::2], (tri-face[0]) @ plane/plane[1]))
                for a, d in zip(q, edges):
                    p = clip(p, cross(p[:, :2]-a, d))
                    if len(p) < 3:
                        break
                plan = area(p)
                if plan < 1e-12:
                    continue
                total += plan
                worst = max(worst, abs(p[:, 2]).max())
                p = clip(p, gauge-p[:, 2])
                if len(p):
                    fit += area(clip(p, gauge+p[:, 2]))
        out.append((worst, total, fit))
    return np.array(out)


# Dwelling. A straight tent between two radial skirts. Leave the upper
# triangles open behind projecting verges; no claim about historic vents.
HALL = (-5., -13.6)
HUTS = ((-14., .0), (-8.5, 7.3))
HALF = 10.8
BENTS = np.linspace(-HALF, HALF, 10)
PITCH = 1.34
RIDGE = 7.08
PIT = -.58
SILL = 3.40
TIE = SILL+.32
STEP = pi/24
HAY = ('rush', 'oat', 'straw', 'reed', 'straw', 'husk', 'oat')
BARK = ('bark', 'umber', 'rust', 'umber', 'bark')


def collar():
    """Pierce a single cross log for the two cropped heads."""
    z = [-2.46, -2.35, -2.13, 2.13, 2.35, 2.46]
    return cut_stock([-.17, -.10, .10, .17], [SILL, TIE], z,
                     lambda i, j, k: not (i == 1 and k in (1, 3)))


def standard():
    """Round below, octagonal shoulders, rectangular stub clear of the plate."""
    m = cut_stock([-.21, -.1, .1, .21], [-.96, SILL, TIE], [-.21, -.11, .11, .21],
                  lambda i, j, k: not j or i == k == 1)
    x, _, z = m.vertices.T
    corners = (abs(x) > .2) & (abs(z) > .2)
    x[corners] *= .73
    z[corners] *= .73
    return m


def shoulder(pillar, tie):
    """Top registration, side engagement and net shoulder from actual faces.

    In a frame centred on the post axis. Both tenon top and bottom rims
    must match; measuring just the outside of the collar misses a bell mouth.
    """
    def walls(t):
        subset = t[(abs(t[:, :, ::2]).max(axis=(1, 2)) < .124) &
                   (np.ptp(t[:, :, 1], axis=1) > .2)]
        return np.unique(subset.reshape(-1, 3), axis=0)
    a, b = walls(pillar), walls(tie)
    table = flat(pillar, SILL, 1)
    if len(a) != 8 or len(b) != 8 or not len(table):
        raise ValueError('lost through tenon')
    dist = np.linalg.norm(a[:, None]-b, axis=2)
    # Trim the octagonal shoulder to the actual breadth of the tie.
    width = tie[:, :, 0]
    cover = 0.
    for face in table[:, :, ::2]:
        p = clip(face, face[:, 0]-width.min())
        if len(p):
            cover += area(clip(p, width.max()-p[:, 0]))
    return max(dist.min(axis=0).max(), dist.min(axis=1).max()), cover


def rod(start, end, r, n=8):
    """Short polygonal stock, cut perpendicular to the axis."""
    axis = trimesh.unitize(np.subtract(end, start))
    up = (1, 0, 0) if abs(axis[0]) < .85 else (0, 1, 0)
    u = trimesh.unitize(np.cross(axis, up))
    v = np.cross(axis, u)
    a = np.arange(n)[:, None]*(2*pi/n)
    p = r*(np.cos(a)*u+np.sin(a)*v)
    return shell([p+start, p+end])


def hoop(x, z, y, r, h, width=.022, n=12):
    a = (np.arange(n)*2+1)*pi/n
    c, s = np.cos(a)/cos(pi/n), np.sin(a)/cos(pi/n)
    return shell([np.column_stack([x+d*c, np.full(n, t), z+d*s])
                  for d, t in [(r, y), (r, y+h), (r+width, y+h), (r+width, y)]], closed=True)


def bents():
    post, tie = standard(), collar()
    for x in BENTS:
        yield 'tie', tie.copy().apply_translation([x, 0, 0])
        for s in SIGNS:
            z = 2.24*s
            yield 'standard', post.copy().apply_translation([x, 0, z])
            for h in (3.04, 3.12, 3.20, 3.28):
                yield 'withe', hoop(x, z, h, .214, .061, n=8)
            yield 'brace', rod([x, TIE, 1.71*s], [x, 5.38, s*.12], .104)
        yield 'king', roundwood(x, 0, [(TIE, .147), (RIDGE-.32, .147)])
        for y in (5.53, 5.61, 6.54):
            yield 'withe', hoop(x, 0, y, .147, .058, n=8)
    for i in (0, 3, 6):
        a, b = BENTS[i:i+4:3]
        for s in SIGNS:
            # The upper flat is hewn to the intrados of the roof poles.
            p = block(a, b, TIE, 4., 2.12, 2.36)
            p.vertices[:, 1] += _V*(RIDGE-PITCH*p.vertices[:, 2]-4.)
            p.vertices[:, 2] *= s
            if s < 0:
                p.faces = p.faces[:, ::-1]
            yield 'plate', p
        yield 'ridge', block(a-1.78*(i == 0), b+1.78*(i == 6), RIDGE-.32, RIDGE, -.15, .15)
    # Trimmers and king posts at the two fan ends.
    for s in SIGNS:
        x = HALF*s
        yield 'lintel', block(x-.13, x+.13, 4.63, 4.87, -1.64, 1.64)
        for z in (-1.54, 1.54):
            yield 'shore', roundwood(x, z, [(-.92, .115), (4.63, .115)])


def pitch(r, small):
    return (4.49 if small else RIDGE)-PITCH*r


def verge(r):
    # Project the two weathering peaks past the open gables.
    return HALF+.94*np.maximum(1.70-r, 0.)


def straight():
    """+Z pitch. Battens below every course; stagger reed heads by half a sheaf."""
    for x in np.linspace(-HALF, HALF, 46):
        r = 5.32*_W
        yield 'pole', solid(np.column_stack([x+.144*(_U-.5), pitch(r, False)+.18*_V, r]))
    for i in range(31):
        start = i*.17
        r = start+.055*_W
        for j in range(3):
            x = verge(r)*(2*(j+_U)/3-1)
            y = pitch(r, False)+.18+_V*(.10+.03*_W)
            yield 'batten', solid(np.column_stack([x, y, r]))
        for j in range(144):
            seed = (29*j+17*i+3*i*j+11*j*j)%83
            u = _W*(.318-.024*seed/83-.007*_U)
            r = start+u
            # Divide at the change in verge slope; a narrow bundle at either end.
            a = j-.5*(i%2 and j > 0)
            b = j+1-.5*(i%2 and j < 143)
            x = verge(r)*(2*(a+(b-a)*_U)/144-1)
            y = pitch(r, False)+.28+.102*(_V+u/.17)
            yield HAY[(seed+i//3)%len(HAY)], solid(np.column_stack([x, y, r]))


def capping():
    for j in range(82):
        x = (j-41)*.304
        yield 'cap' if j%5 else 'husk', rod([x, 7.52, 0], [x+.304, 7.52, 0], .224, 12)
    for j in range(-13, 14):
        x = .94*j
        yield 'binder', rod([x, 7.80, 0], [x, 7.18, .41], .036)
        yield 'binder', rod([x, 7.80, 0], [x, 7.18, -.41], .036)


def arc(r, theta, h):
    return solid(np.column_stack([r*np.sin(theta), h, r*np.cos(theta)]))


def skirt(small=False, bark=False, door=True):
    """One half of a polygonal fan round the +X end. Apex open on round huts.
    Stop both rafters and thatch over a real four-sector entry, not a painted door.
    """
    first, end = (2, 20) if small else (10, 31)
    stop = 11 if small else 21
    palette = BARK if bark else HAY
    for j in range(24):
        gap = door and 10 <= j < 14
        r0 = first*.17
        r1 = .17*(stop if gap else end)+.12
        a = (j+.5)*STEP
        yield 'fan', rod([r0*sin(a), pitch(r0, small)+.09, r0*cos(a)],
                         [r1*sin(a), pitch(r1, small)+.09, r1*cos(a)], .073)
        for i in range(first, stop if gap else end):
            r = i*.17+.055*_W
            y = pitch(r, small)+.18+_V*(.1+.03*_W)
            yield 'switch', arc(r, (j+_U)*STEP, y)
            for k in range(2):
                seed = (53*i+21*j+17*k+3*i*j)%67
                u = _W*(.322-.021*seed/67-.006*_U)
                r = i*.17+u
                y = pitch(r, small)+.28+.102*(_V+u/.17)
                yield palette[(seed+i//4)%len(palette)], arc(r, (j+.5*(k+_U))*STEP, y)
    if small and door:
        for h in (3.88, 4.02, 4.31):
            yield 'withe', hoop(0, 0, h, .355, .093, width=.056, n=24)
        for j in range(4):
            a = (j+.5)*pi/2
            yield 'shore', roundwood(.91*cos(a), .91*sin(a), [(-.80, .104), (2.91, .104)])
        yield 'tie', hoop(0, 0, 2.91, .81, .20, .197, n=16)
    elif not small:
        for j in range(12):
            a, b = j*STEP*2, (j+1)*STEP*2
            yield 'lintel', rod([1.70*sin(a), 4.67, 1.70*cos(a)],
                                [1.70*sin(b), 4.67, 1.70*cos(b)], .13)
        for a in (4*STEP, 12*STEP, 20*STEP):
            yield 'shore', roundwood(1.70*sin(a), 1.70*cos(a), [(-.84, .106), (4.57, .106)])


def porch(small=False):
    """A descending bark-lined passage, framed independently of the fan."""
    a, b, width = (1.96, 4.02, .55) if small else (3.62, 5.94, .90)
    for x in (a, b-.23):
        for s in SIGNS:
            yield 'jamb', roundwood(x, s*width, [(-.8, .086), (1.48, .086)])
        yield 'lintel', block(x-.1, x+.1, 1.48, 1.65, -width-.12, width+.12)
    for s in SIGNS:
        for j in range(12):
            x = a+(b-a)*(j+.5)/12
            yield 'screen', roundwood(x, s*(width+.145), [(PIT, .078), (1.6, .078)])
        for j in range(20):
            x = a+(j+_U)*(b-a)/20
            z = (width+.31)*_W
            y = 1.65+.42*(width+.31-z)+.167*_V
            yield BARK[j%5], solid(np.column_stack([x, y, z])).apply_scale([s, 1, s]).apply_translation(
                [a+b if s < 0 else 0, 0, 0])
    yield 'porch', rod([a, 1.86+.42*(width+.31), 0], [b+.08, 1.86+.42*(width+.31), 0], .102)
    for j in range(4):
        x = b-1.28+.32*j
        yield 'tread', block(x, x+.32, PIT-.05, PIT*(3-j)/4, -width+.09, width-.09)


def floor(small=False):
    """Inset rush strips on a recessed obround floor, split stave lining."""
    r, length = (3.05, 0) if small else (4.90, 11.1)
    n = 24 if small else 40
    for j in range(-n, n):
        z = r*(j+_W)/n
        span = length+np.sqrt(np.maximum(0., r*r-z*z))
        for k in range(8):
            x = span*((k+_U)/4-1)
            colour = ('mat', 'rushmat', 'rushmat', 'mat')[(k-j)%4]
            # Cut a short flat instead of collapsing vertices at a pole.
            if not length:
                x = np.where(span < .01, .10*((k+_U)/4-1), x)
            yield colour, solid(np.column_stack([x, PIT-.042+.042*_V, z]))
    for s in SIGNS:
        if length:
            for x in np.linspace(-length, length, 140, endpoint=False):
                yield 'stave', roundwood(x, r*s, [(PIT-.21, .075), (.22, .075)])
        for j in range(64):
            if (not small or s > 0) and 27 <= j < 37:
                continue
            a = (j+.5)*pi/64
            yield 'stave', roundwood(s*(length+r*sin(a)), r*cos(a), [(PIT-.21, .071), (.22, .071)])


def basket(x, z, scale):
    """Flared open work baskets. Continuous hoops alternate with upright splints."""
    for i in range(10):
        y = i*.044*scale
        yield 'wicker' if i%3 else 'binder', hoop(x, z, PIT+y, (.21+.009*i)*scale,
                                                .043*scale, .014*scale)
    for i in range(12):
        a = i*pi/6
        yield 'splint', rod([x+.226*scale*sin(a), PIT, z+.226*scale*cos(a)],
                            [x+.32*scale*sin(a), PIT+.46*scale, z+.32*scale*cos(a)], .012*scale)


def household(small=False):
    for x in ([0.] if small else [-7.2, 0., 7.2]):
        yield 'char', roundwood(x, 0, [(PIT, .69), (PIT+.034, .69)], 16)
        for j in range(3):
            for s in SIGNS:
                h = PIT+.089+.11*j
                if j%2:
                    yield 'ember', rod([x-.45, h, .21*s], [x+.45, h, .21*s], .055)
                else:
                    yield 'char', rod([x+.21*s, h, -.45], [x+.21*s, h, .45], .055)
    if small:
        yield from basket(-1.88, 0, .83)
        return
    for i in range(9):
        x = (BENTS[i]+BENTS[i+1])/2
        for s in SIGNS:
            for u in (-.72, .72):
                yield 'sleeper', block(x+u-.09, x+u+.09, PIT, -.27, 2.52*s-.91, 2.52*s+.91)
            for j in range(9):
                z = 2.52*s+.20*(j-4)
                yield 'bench', block(x-.972, x+.972, -.27, -.18, z-.097, z+.097)
            if (i+s)%3:
                yield from basket(x-.72*s, 1.19*s, .82+.11*(i%4))
            for z in (1.72, 3.28):
                yield 'rail', rod([x-1., 1.75, z*s], [x+1., 1.75, z*s], .06)
                for d in (-.93, .93):
                    yield 'stake', roundwood(x+d, z*s, [(-.18, .045), (1.69, .045)])
            for j in range(11):
                u = x+(j-5)*.171
                yield 'rack', rod([u, 1.84, 1.71*s], [u, 1.84, 3.29*s], .032)


def long_pit():
    yield from floor()
    yield from bents()
    yield from household()
    yield from capping()
    for i in (0, 2):
        yield from place(straight(), 0, 0, i)
        x = HALF if not i else -HALF
        yield from place(skirt(), x, 0, i)
        yield from place(porch(), x, 0, i)


def round_pit(bark):
    yield from floor(True)
    yield from household(True)
    yield from porch(True)
    yield from skirt(True, bark)
    yield from place(skirt(True, bark, False), 0, 0, 2)


def members():
    yield from stages()
    yield from place(long_pit(), *HALL)
    for j, (x, z) in enumerate(HUTS):
        yield from place(round_pit(j == 1), x, z, 1+j)
