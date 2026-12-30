"""Venezia · three sixteenth-century Arsenale galley slips, metres, Y up.

An interpretation in timber, not a survey. The hulls, chocks and ways share
one launch gradient towards -Z. The open trusses above them are level.
The slips show framing, partial planking and the fitting of a rowing frame.
"""
from math import pi

import numpy as np

from .garan import place, slope
from .stave import _round_stock
from .woolhall import block, cut_stock


BENTS = range(-24, 25, 3)
BEDS = range(-21, 22, 3)
STATIONS = range(-22, 22)
LANES = (-16, 0, 16)
SIDES = (-1, 1)
# A square end cut through a principal of vertical depth .63, pitch 3:5.
SHOULDER = 14.11 - .6 * .34
HEAD = .34 + .63 * .6 / (1 + .6**2)


def cradle(flare=.10):
    """Slide both cheeks along Z into the oak bed, then drift once across X.

    Shape the undercut *before* tapering the drift: even the oblique exits
    through the flanks of the tails must lie on the drift's two planes.
    """
    if not .05 <= flare <= .15:
        raise ValueError('cradle undercut')
    zs = [-.45, -.08, .08, .45]
    bed = cut_stock([-2, -1.08, -.56, .56, 1.08, 2], [0, .16, .26, .40, .50], zs,
                    lambda i, j, k: not (i in (1, 3) and j or j == 2 and k == 1))
    jaw = cut_stock([.28, .56, 1.08, 1.4], [.16, .26, .40, .50, .96], zs,
                    lambda i, j, k: j == 3 or i == 1 and (j, k) != (1, 1))
    x, y, _ = jaw.vertices.T
    top = y > .50
    y[top] -= .25 * (x[top] - .28)
    for m in (bed, jaw):
        x, y, _ = m.vertices.T
        edge = (abs(x) > .5) & (abs(x) < 1.1) & (y >= .16) & (y <= .50)
        x[edge] += np.sign(.82 - abs(x[edge])) * np.sign(x[edge]) * flare * (y[edge] - .16) / .34
    drift = block(-2.4, 2.4, .26, .40, -.08, .08)
    for role, m in [('bed', bed), ('port', jaw.copy().apply_scale([-1, 1, 1])),
                    ('starboard', jaw), ('drift', drift)]:
        x, _, z = m.vertices.T
        bore = abs(z) < .1
        z[bore] *= 1 + .15 * x[bore]
        yield role, m


def hanger(w=.10):
    """Monaco clear of the tie, carried between the principals. A single
    wrought U passes below the tie; a headed bolt takes a tapered cotter.
    """
    if not .08 <= w <= .13:
        raise ValueError('bolt half-width')
    h = 10.76
    # Blind strut housings stop short of the through bolt at every gauge.
    king = cut_stock([-.34, -.22, -w, 0, w, .22, .34],
                     [10.16, 10.54, h-w, h+w, 11.12, SHOULDER, 14.74], [-.28, -.16, .16, .28],
                     lambda i, j, k: not (i in (2, 3) and j == 2 or
                                          i in (0, 5) and 1 <= j <= 3 and k == 1))
    x, y, _ = king.vertices.T
    ends = (y > 14) & (abs(x) == .34)
    x[ends] = np.sign(x[ends]) * HEAD
    y[y > 14] -= .6 * abs(x[y > 14])
    yield 'monaco', king
    yield 'stirrup', cut_stock([-.22, -w, w, .22], [9.32, 9.4, h-w, h+w, 11.02],
                               [-.36, -.28, .28, .36],
                               lambda i, j, k: j == 0 or k != 1 and (i, j) != (1, 2))
    bolt = cut_stock([-.16, -w, w, .16], [h-.16, h-w, h-.04, h+.04, h+w, h+.16],
                     [-.46, -.36, .36, .46, .60],
                     lambda i, j, k: k == 0 or i == 1 and 1 <= j <= 3 and (j, k) != (2, 2))
    cotter = block(-.31, .31, h-.04, h+.04, .36, .46)
    for role, m in [('bolt', bolt), ('cotter', cotter)]:
        x, y, z = m.vertices.T
        lip = (y == h+.04) & (z >= .36) & (z <= .46)
        y[lip] -= .08 * x[lip]
        yield role, m


def truss(w=.10):
    """Double stopped heel seats, each cut into only the middle of the tie."""
    yield 'tie', cut_stock([-8, -7.66, -7.28, -6.85, 6.85, 7.28, 7.66, 8],
                           [9.4, 9.74, 9.88, 10], [-.28, -.21, .21, .28],
                           lambda i, j, k: k != 1 or j < (3, 1, 2, 3, 2, 1, 3)[i])
    yield from hanger(w)
    for s in SIDES:
        blade = cut_stock([.34, 6.85, 7.28, 7.66], [9.74, 9.88, 10, 10.63], [-.21, .21],
                          lambda i, j, k: i+j >= 2)
        x, y, _ = blade.vertices.T
        x[(x < 1) & (y > 10)] = HEAD
        y[y > 10] = 14.74 - .6 * x[y > 10]
        y[(x < 1) & (y == 10)] = SHOULDER
        yield 'principal', blade.apply_scale([s, 1, 1])
        # Square foot in the housing, then rise to a flush cut at the blade.
        strut = cut_stock([.22, .34, 4], [10.54, 11.12], [-.16, .16], lambda *_: True)
        x, y, _ = strut.vertices.T
        x[x > 1] = (14.11 + .48 * .34 - y[x > 1]) / 1.08
        y += .48 * np.maximum(0, x - .34)
        yield 'strut', strut.apply_scale([s, 1, 1])


def station(i):
    """A frame's two faces and the two sides of its square keel fastening."""
    return i+.39, i+.45, i+.55, i+.61


def sheer(course, z):
    return 1.12 + course/10 * (2.9 + 1.55 * (z/22)**4)


def mould(mesh):
    """Fair both sides outward while keeping the pin bore straight."""
    # cut_stock winds opposite faces by reversing each quad. That swaps
    # diagonals: harmless on a plane but opens a slit once the planks twist.
    # Rotate the negative quads one corner before bending the stock.
    quads = mesh.faces.reshape(-1, 2, 3)
    negative = mesh.face_normals[::2].sum(axis=1) < 0
    a, b, c = quads[negative, 0].T
    d = quads[negative, 1, 2]
    quads[negative] = np.column_stack((b, c, d, b, d, a)).reshape(-1, 2, 3)
    x, y, z = mesh.vertices.T
    side = np.where(abs(x) <= .05, 0, np.sign(x))
    x += side * 3.1 * (1 - (1-y/10)**3) * (1 - (z/22)**2)
    y[:] = sheer(y, z)
    return mesh


def backbone():
    """Bore keel and rising keelson together. The floors go between them."""
    zs = [-22, *(z for i in STATIONS for z in station(i)), 22]

    def keep(i, j, k):
        return i != 1 or k % 4 != 2

    yield 'keel', cut_stock([-.28, -.05, .05, .28], [.50, 1.12], zs, keep)
    beam = cut_stock([-.11, -.05, .05, .11], [0, .22], zs, keep)
    beam.vertices[:, 1] += sheer(1, beam.vertices[:, 2])
    yield 'keelson', beam


def frame(i):
    """One continuous floor. Its two inside tongues lap the outsides of
    the futtocks from the second to the fourth seam of the planking.
    """
    zs = station(i)
    floor = cut_stock([-.28, -.195, -.11, -.05, .05, .11, .195, .28], range(5), zs,
                      lambda a, j, k: (j == 0 and (a, k) != (3, 1)) or
                      (j == 1 and a in (0, 1, 5, 6)) or a in (1, 5))
    yield 'floor', mould(floor)
    for side in SIDES:
        xs = sorted(side*x for x in (.11, .195, .28))
        yield 'futtock', mould(cut_stock(xs, range(2, 11), zs,
                                         lambda a, j, k: j >= 2 or a == (side > 0)))
    pin = block(-.05, .05, .50, 1, zs[1], zs[2])
    _, y, z = pin.vertices.T
    y[y == 1] = sheer(1, z[y == 1]) + .25
    yield 'trenail', pin


def shell(courses):
    """One half hull. Split every strake at the same stations as the ribs."""
    for a in range(-22, 22, 4):
        zs = [a, *(z for i in range(a, a+4) for z in station(i)), a+4]
        for j in range(10):
            if j in (5, 9):
                role, thickness = ('wale' if j == 5 else 'gunwale'), .15
            elif j < courses:
                role, thickness = ('garboard' if j == 0 else 'strake'), .09
            else:
                continue
            yield role, mould(cut_stock([.28, .28+thickness], [j, j+1], zs, lambda *_: True))


def galley(courses):
    yield from backbone()
    for i in STATIONS:
        yield from frame(i)
    for role, m in shell(courses):
        yield role, m.copy().apply_scale([-1, 1, 1])
        yield role, m
    for s in SIDES:
        stem = block(-.43, .43, .50, 6.1, 22, 22.42)
        x, y, z = stem.vertices.T
        z[z > 22] += .15 * (y[z > 22] - .50)
        yield 'stem', stem.apply_scale([1, 1, s])
    if courses != 10:
        return
    # Project the rowing frame beyond both wales. Each beam follows the sheer.
    zs = [z for i in range(-16, 16) for z in station(i)]
    for i in range(-16, 16):
        beam = cut_stock([-4.25, 4.25], [0, .16], station(i), lambda *_: True)
        beam.vertices[:, 1] += sheer(10, beam.vertices[:, 2])
        yield 'bank', beam
    for a, b, role in [(-4.25, -4, 'outrigger'), (4, 4.25, 'outrigger'), (-.58, .58, 'corsia')]:
        rail = cut_stock([a, b], [0, .21], zs, lambda *_: True)
        rail.vertices[:, 1] += .16 + sheer(10, rail.vertices[:, 2])
        yield role, rail
    tops = sheer(10, np.array(zs)) + .37
    for s in SIDES:
        for i in range(-15, 15):
            z = i+.5
            peg = _round_stock((s*4.13, 0, z), (s*4.13, .38, z), .06)
            peg.vertices[:, 1] += np.interp(peg.vertices[:, 2], zs, tops)
            yield 'thole', peg
    yield 'spur', block(-.18, .18, 6.1, 6.36, -28, -22)


def grade(z):
    return .22 + (z+24)/24


def slip(courses):
    def inclined():
        for s in SIDES:
            yield 'way', block(s*1.6-.24, s*1.6+.24, -.44, 0, -30, 24.25)
        for z in BEDS:
            yield from place(cradle(), 0, z)
        yield from galley(courses)

    for z in range(-27, 25, 3):
        for s in SIDES:
            pile = block(s*1.6-.22, s*1.6+.22, -1, 1, z-.22, z+.22)
            _, y, u = pile.vertices.T
            y[y > 0] = grade(u[y > 0]) - .44
            yield 'pile', pile
    for role, m in inclined():
        m.vertices[:, 1] += grade(m.vertices[:, 2])
        yield role, m


def quay():
    """A common pile walk for adjacent roofs, with paired curved knees."""
    for x in (-1.25, 0, 1.25):
        yield 'stringer', block(x-.21, x+.21, -.21, .05, -31, 26)
    for i in range(-62, 52):
        yield 'walk' if i % 4 else 'heart', block(-1.6, 1.6, .05, .22, i/2, i/2+.5)
    for z in range(-30, 25, 3):
        for x in (-1.25, 1.25):
            yield 'pile', block(x-.22, x+.22, -1, -.55, z-.22, z+.22)
        yield 'bearer', block(-1.6, 1.6, -.55, -.21, z-.28, z+.28)
    yield 'plate', block(-.42, .42, 8.95, 9.4, -24.7, 24.7)
    knee = cut_stock([-.21, .21], range(11), [0, 1], lambda *_: True)
    _, y, z = knee.vertices.T
    angle = y * (pi/20)
    y[:] = 8.95 - (2.45 - .65*z) * (1 - np.sin(angle))
    z[:] = .36 + (1.14 - .39*z) * (1 - np.cos(angle))
    # The parameter running from the intrados to the outside points back to the post.
    knee.invert()
    for u in BENTS:
        yield 'mast', block(-.36, .36, .22, 8.95, u-.36, u+.36)
        for s in SIDES:
            if u+3*s in BENTS:
                yield 'knee', knee.copy().apply_scale([1, 1, s]).apply_translation([0, 0, u])
    # Painted mooring piles with two helical bands at the head of the walk.
    for z in (-30, -27):
        yield 'post', _round_stock((0, .22, z), (0, 3.42, z), .23)
        for d, role in enumerate(('ivory', 'rosso')):
            ribbon = cut_stock([.23, .27], range(33), range(9), lambda *_: True)
            r, h, t = ribbon.vertices.copy().T
            a = pi * (d + t/8 + h/8)
            ribbon.vertices[:] = np.column_stack((r*np.cos(a), .22+h/10, z+r*np.sin(a)))
            yield role, ribbon
        yield 'oro', _round_stock((0, 3.42, z), (0, 3.6, z), .3)


def pitch(x, z):
    return 14.74 - .6*x


def roof_half():
    for x in (0, 1.36, 2.86, 4.36, 5.86, 7.36):
        yield slope('purlin', x, x+.24, -25, 25, pitch, .26)
    for i in range(100):
        z = i*.5-25
        yield slope('rafter', 0, 7.92, z+.17, z+.33, lambda x, z: pitch(x, z)+.26, .20)
    for j in range(16):
        x = j*.495
        yield slope('sarking', x, x+.495, -25, 25, lambda x, z: pitch(x, z)+.46, .08)
    # Dished terracotta pans. The high edges meet beneath a raised cover roll.
    pan = cut_stock([0, .485], [0, .065], [0, .25, .5], lambda *_: True)
    x, y, z = pan.vertices.T
    y += .54 - .6*x + .20*abs(z-.25)
    cover = cut_stock([0, 1.94], [0, .06], [-.12, -.065, 0, .065, .12], lambda *_: True)
    x, y, z = cover.vertices.T
    y += .655 - .6*x + .075*(1-(z/.12)**2)
    for i in range(100):
        z = i*.5-25
        for j in range(16):
            u = .16 + j*.485
            role = ('coppo', 'laterizio', 'coppo', 'cotto', 'laterizio')[(i*7+j*3+i*j) % 5]
            yield role, pan.copy().apply_translation([u, pitch(u, z), z])
        if i:
            for j in range(4):
                u = .16 + j*1.94
                yield 'roll', cover.copy().apply_translation([u, pitch(u, z), z])
    yield slope('ridge', 0, .16, -25, 25, lambda x, z: pitch(x, z)+.54, .30)
    for a in (-25.14, 25):
        yield slope('rosso', 0, 7.92, a, a+.14, lambda x, z: pitch(x, z)-.06, .66)
        for j in range(33):
            x = j*.24
            z = a-.035 if a < 0 else a+.14
            yield slope('oro' if j % 2 else 'ivory', x, x+.24, z, z+.035,
                        lambda x, z: pitch(x, z)+.06, .16 if j % 2 else .40)


def standard():
    """Six free tails on a wind-bent field above the water gable."""
    yield 'staff', _round_stock((0, 15.58, -24), (0, 21, -24), .10)
    yield 'oro', _round_stock((0, 21, -24), (0, 21.32, -24), .16)
    for j in range(6):
        for i in range(22-j % 3):
            x, y = .10 + .28*i, 17.6 + j*.48
            m = block(x, x+.28, y, y+.48 if i < 10 else y+.32, -.022, .022)
            u, v, z = m.vertices.T
            z += -24 + .29*np.sin(2*(u-.10))
            v -= .016*(u-.10)**2
            gold = i in (0, 9, 19) or i < 10 and (j in (0, 5) or abs(2*i-9)+abs(2*j-5) == 4)
            yield 'oro' if gold else 'rosso', m


def members():
    yield 'lagoon', block(-31, 31, -1.5, -1, -36, 28)
    for x in (-24, -8, 8, 24):
        yield from place(quay(), x, 0)
        yield 'gutter', block(x-.08, x+.08, 10.31, 10.56, -25, 25)
    for x, courses in zip(LANES, (5, 10, 0)):
        yield from place(slip(courses), x, 0)
        for z in BENTS:
            yield from place(truss(), x, z)
        for turn in (0, 2):
            yield from place(roof_half(), x, 0, turn)
        yield from place(standard(), x, 0)
