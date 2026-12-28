"""Dai-tenshu: stone cellar, five receding timber stages and an irimoya crown."""
from math import cos, pi

import numpy as np

from core.architectural_geometry import extrude_profile

from .kigumi import block, sori, tokyo, wedged_bent
from .historic import hull

SIDES = (-1, 1)


def batter(course):
    return 4*(1-course/12)**2


def ishigaki():
    # Front and rear own the corner on even lifts; the returns own it on odd ones.
    for k in range(12):
        y = .6*k
        for turn in range(4):
            a, b = (12, 10) if turn%2 == 0 else (10, 12)
            long = turn%2 == k%2
            inset = 0 if long else 1.2
            end = 2.8 if long else 1.45
            gate = turn == 0 and 5 <= k < 10
            for sign in SIDES:
                def edges(offset):
                    r = a+offset-inset
                    return [*np.linspace(1.5 if gate else 0, r-end, a//2+1), r]
                for i in range(a//2+1):
                    stone = block(0, 1, y, y+.6, 0, 1)
                    for p in stone.vertices:
                        offset = batter(k+round((p[1]-y)/.6))
                        x = sign*edges(offset)[i+int(p[0])]
                        z = -b-offset+1.2*p[2]
                        for _ in range(turn):
                            x, z = -z, x
                        p[0], p[2] = x, z
                    if sign == -1:
                        stone.invert()
                    yield 'sangi' if long and i == a//2 else 'ishi', stone
    yield 'cellar', block(-11, 11, 0, 3, -9, 9)
    yield 'threshold', block(-1.5, 1.5, 2.7, 3, -10-batter(5)+1.2, -9)
    for i in range(16):
        z = -10-batter(5)+(i-16)*.30
        yield 'approach', block(-1.5, 1.5, 0, 3*(i+1)/16, z, z+.30)


def stair(y, sign):
    # Parallel switchback flights; nosings finish flush with the landing edge.
    x = .8*sign
    for i in range(20):
        z = sign*(.24*i-2.28)
        yield 'tread', block(x-.66, x+.66, y+.2*i+.10, y+.2*i+.2, z-.12, z+.12)
    for c in (x-.53, x+.53):
        profile = [(-2.4, 0)]
        for i in range(20):
            profile.extend([(.24*j-2.4, .2*i+.1) for j in (i, i+1)])
        profile.extend([(2.4, 3.76), (-2.112, 0)])
        beam = extrude_profile(profile, .17)
        beam.vertices[:] = beam.vertices[:, [2, 1, 0]]*[-sign, 1, sign]+[c, y, 0]
        yield 'string', beam


def chutes():
    """Overhang the lip of the batter; leave the outboard end open below."""
    for x in (-5.6, 5.6):
        for s in SIDES:
            u = x+s*.92
            yield 'outrigger', block(u-.1, u+.1, 7.3, 7.6, -11.22, -8.08)
            yield 'cheek', block(u-.1, u+.1, 7.6, 9.65, -11.22, -8.08)
        yield 'dropboard', block(x-.82, x+.82, 7.48, 7.6, -10.3, -8.08)
        yield 'apron', block(x-.82, x+.82, 7.3, 9.65, -11.22, -11.04)
        yield 'hood', hull([(u, 9.65+.26*(z+11.22)+h, z) for h in (0, .16)
                            for u in (x-1.22, x+1.22) for z in (-11.22, -8)])


def deck(a, b, y, bearing):
    # Continuous trimmers either side of the well. Leave sockets for both masts.
    for s in SIDES:
        x = s*1.6
        yield 'trimmer', block(x-.1, x+.1, y-.48, y-.12, -bearing, bearing)
    for lo, hi in ((-b, -2.4), (-2.4, -.4), (-.4, .4), (.4, 2.4), (2.4, b)):
        cuts = [(-a, a)] if abs((lo+hi)/2)>2.4 else [(-a, -1.5), (1.5, a)]
        if lo == -.4:
            cuts = [(-a, -2.9), (-2.1, -1.5), (1.5, 2.1), (2.9, a)]
        edges = np.linspace(lo, hi, round((hi-lo)/.27)+1)
        for p, q in zip(edges, edges[1:]):
            for l, r in cuts:
                yield 'board', block(l, r, y-.12, y, p, q)
    # Run perpendicular to the lower keta, clear of the mast sockets.
    for s in SIDES:
        for x in np.linspace(3, a-.1, round(a-3)+2):
            yield 'joist', block(s*x-.1, s*x+.1, y-.48, y-.12, -bearing, bearing)
        for z in np.linspace(2.5, b-.1, round(b-2.5)+2):
            yield 'header', block(-1.5, 1.5, y-.48, y-.12, s*z-.1, s*z+.1)


def walls(a, b, y, level, portals=()):
    for turn in range(4):
        half, depth = (a, b) if turn%2 == 0 else (b, a)
        n = round(half/1.42)
        for i in range(n):
            l, r = np.linspace(-half+.2, half-.2, n+1)[i:i+2]
            def panel(role, u, v, lo, hi, thickness=.16):
                m = block(u, v, y+lo, y+hi, -depth-thickness/2, -depth+thickness/2)
                for _ in range(turn):
                    m.vertices[:, [0, 2]] = m.vertices[:, [2, 0]]*[-1, 1]
                return role, m
            if turn in portals and l < 1 and r > -1:
                if l < -1:
                    yield panel('plaster', l, -1, 0, 2.4)
                if r > 1:
                    yield panel('plaster', 1, r, 0, 2.4)
                yield panel('lintel', l, r, 2.4, 2.53, .32)
                yield panel('plaster', l, r, 2.53, 3.52)
                continue
            if level == turn == 0 and abs(abs((l+r)/2)-5.6)<1.4:
                c = np.sign(l+r)*5.6
                yield panel('plaster', l, c-.82, 0, 2.65)
                yield panel('plaster', c+.82, r, 0, 2.65)
                yield panel('plaster', c-.82, c+.82, 0, .6)
                yield panel('plaster', l, r, 2.65, 3.52)
                continue
            yield panel('plaster', l, r, 0, 1.06)
            yield panel('plaster', l, r, 2.14, 3.52)
            c = (l+r)/2
            for u, v in ((l, c-.68), (c+.68, r)):
                yield panel('plaster', u, v, 1.06, 2.14)
            for x in np.linspace(c-.64, c+.64, 7):
                yield panel('renji', x-.043, x+.043, 1.06, 2.14, .19)
            for h in (.94, 2.14):
                yield panel('sill', c-.79, c+.79, h, h+.12, .29)


def hafu(z, y, curved):
    half = 3.3
    def height(x):
        t = abs(x)/half
        return y+(1.65*(1+cos(pi*t))/2 if curved else 2.15*(1-t))
    for l, r in zip(np.linspace(-half, half, 25), np.linspace(-half, half, 25)[1:]):
        for role, front, back, low, high in [('gable', z, z+.2, None, 0),
                                             ('barge', z-.25, z, -.16, .08),
                                             ('cap', z-.32, z+2.6, .08, .22)]:
            yield role, hull([(x, h, d) for x in (l, r) for d in (front, back)
                              for h in (y-.22 if low is None else height(x)+low, height(x)+high)])


def members(linked=False):
    yield from ishigaki()
    yield from chutes()
    for x in (-2.5, 2.5):
        yield 'shinbashira', block(x-.4, x+.4, 3, 26.52, -.4, .4)
    for k in range(5):
        a, b, y = 10-1.25*k, 8-k, 7+4*k
        yield from stair(y-4, (-1)**k)
        yield from deck(a+.2, b+.2, y, b+.2 if not k else b+1.2)
        if k == 4:
            yield 'landing', block(-1.5, .1, y-.12, y, -2.4, 2.4)
        yield from walls(a, b, y, k, (1, 2) if linked and k < 2 else ())
        for z in (-b, -2.8, 2.8, b):
            yield from wedged_bent(a, z, y, y+3.18)
            yield 'keta', block(-a-.2, a+.2, y+3.18, y+3.52, z-.2, z+.2)
            if not k:
                for x in (-a, -5, 5, a):
                    yield 'cellarpost', block(x-.22, x+.22, 3, 6.18, z-.2, z+.2)
                yield 'sleeper', block(-a-.2, a+.2, 6.18, 6.52, z-.2, z+.2)
        for s in SIDES:
            yield 'purlin', block(-a-.12, a+.12, y+4.16, y+4.32,
                                   s*(b+.73)-.1, s*(b+.73)+.1)
            for x in np.linspace(-a, a, 9):
                yield from tokyo(x, y+3.52, s*b, s)
        yield from sori(a+2, b+2, 3 if k == 4 else 3.25, 1.42, y+3.97)
        if k in (0, 2):
            yield from hafu(-b-2, y+4.22, k == 2)
    # Transfer the ridge through two short struts to the paired great pillars.
    yield 'crown', block(-3.6, 3.6, 26.52, 27, -.32, .32)
    yield 'munagi', block(-3.8, 3.8, 30.28, 30.6, -.23, .23)
    for s in SIDES:
        yield 'tsuka', block(s*2.5-.2, s*2.5+.2, 27, 30.28, -.2, .2)
        yield 'uppergable', hull([(s*x, h, z) for x in (3.8, 4) for z, h in
                                   ((-3, 28.39), (3, 28.39), (0, 30.8))])
        for i in range(40):
            yield 'cap', hull([(x, 28.39+.803*t+h, s*(3-t)) for t in (0, 3)
                               for x in (-4.4+.22*i, -4.18+.22*i) for h in (0, .19)])
        for i in range(7):
            x = s*(3.85+.015*i*i)
            yield 'shachi', block(x-.24, x+.24, 31.3+i*.15, 31.45+i*.15, -.25, .25)
    yield 'ridge', block(-4.55, 4.55, 30.98, 31.3, -.23, .23)
