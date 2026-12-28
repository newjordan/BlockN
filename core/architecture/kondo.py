"""Seven-by-five bay kondō, Y up; approach from negative Z. Units: metres."""
import numpy as np

from .kigumi import block, mitesaki, sori, splice, wedged_bent

OUTER = range(-14, 15, 4)
INNER = range(-10, 11, 4)


def terrace():
    yield 'plinth', block(-16.8, 16.8, 0, .72, -12.8, 12.8)
    for i in range(6):
        z = -15.2+i*.4
        yield 'approach', block(-4, 4, 0, (i+1)*.2, z, z+.4)
    for x in np.linspace(-16.3, 16.3, 42):
        yield 'joist', block(x-.12, x+.12, .72, 1.08, -12.8, 12.8)
    for i in range(64):
        z = -12.8+.4*i
        yield 'board', block(-16.8, 16.8, 1.08, 1.2, z, z+.4)
    for i in range(4):
        w = 1.65-.12*i
        yield 'dais', block(-w, w, 1.2+.2*i, 1.4+.2*i, .3*i, 5-.18*i)
    for x in (-.85, .85):
        for z in (2.6, 3.6):
            yield 'altarleg', block(x-.1, x+.1, 2, 3, z-.1, z+.1)
    yield 'altar', block(-1.18, 1.18, 3, 3.22, 2.3, 3.9)


def screens(opening):
    """Four leaves per bay. Inner pair slide onto the stationary outer pair."""
    if not 0 <= opening <= 1:
        raise ValueError('opening outside track')
    for turn in range(4):
        span, depth = (14, 10) if turn%2 == 0 else (10, 14)
        def stock(role, a, b, y, top, z, thick):
            m = block(a, b, y, top, z-thick/2, z+thick/2)
            for _ in range(turn):
                m.vertices[:, [0, 2]] = m.vertices[:, [2, 0]]*[-1, 1]
            return role, m
        for c in range(2-span, span, 4):
            for y in (1.2, 4.6):
                for off in (-.14, 0, .14):
                    yield stock('track', c-1.8, c+1.8, y, y+.08, -depth+off, .04)
            yield stock('lintel', c-1.8, c+1.8, 4.68, 5, -depth, .34)
            yield stock('paper', c-1.8, c+1.8, 5, 6.6, -depth, .08)
            for s in (-1, 1):
                for sliding in (False, True):
                    travel = opening if turn == 0 and abs(c) <= 4 else 0
                    x = c+s*(.45+.9*travel if sliding else 1.35)
                    z = -depth+(.07 if sliding else -.07)
                    for u in (x-.42, x+.42):
                        yield stock('stile', u-.03, u+.03, 1.2, 4.68, z, .09)
                    yield stock('kick', x-.39, x+.39, 1.2, 2, z, .09)
                    yield stock('paper', x-.39, x+.39, 2, 4.68, z+.025, .02)
                    for y in np.linspace(2, 4.62, 10):
                        yield stock('kumiko', x-.39, x+.39, y, y+.06, z-.02, .05)


def coffers():
    # Long carriers over four ranks of interior columns. Each bay gets a
    # 4x4 array of recessed gilt panels resting on the transverse ribs.
    for z in (-6, -2, 2, 6):
        yield 'carrier', block(-10.3, 10.3, 14.6, 15, z-.2, z+.2)
    for z in (-4, 0, 4):
        for x in range(-10, 11):
            yield 'rib', block(x-.085, x+.085, 15, 15.36, z-2, z+2)
        for x in range(-10, 10):
            for j in range(5):
                u = z-2+j
                yield 'crossrib', block(x+.085, x+.915, 15, 15.36,
                                        max(z-2,u-.075), min(z+2,u+.075))
                if j < 4:
                    yield 'gilt', block(x, x+1, 15.36, 15.44, u, u+1)
                    yield 'boss', block(x+.33, x+.67, 15.29, 15.36, u+.33, u+.67)


def roof(upper):
    axes, depth, head = (INNER, 6, 14.6) if upper else (OUTER, 10, 6.6)
    width = axes[-1]
    for x in axes:
        if upper:
            for role, mesh in wedged_bent(1, 0, .6, head/2):
                mesh.vertices[:] = mesh.vertices[:, [2,1,0]]*[-2,2,2]+[x,0,0]
                yield role, mesh
        for s in (-1, 1):
            z = s*depth
            yield 'column', block(x-.2, x+.2, 1.2, head, z-.2, z+.2)
            for role, mesh in mitesaki(x, head, z, s):
                # Upper brackets project outside the ceiling carriers.
                if upper:
                    mesh.apply_translation([0,.4,0])
                    mesh.vertices[:,2] = z+(mesh.vertices[:,2]-z)*.75+s*.19
                yield role, mesh
    if not upper:
        for x in (-width, width):
            for z in (-6,-2,2,6):
                yield 'column', block(x-.2, x+.2, 1.2, head, z-.2, z+.2)
                yield 'cap', block(x-.3, x+.3, head, head+1.8, z-.3, z+.3)
            yield 'sidebeam', block(x-.2,x+.2,head+1.8,head+2.2,-9.8,9.8)
    base = head+2.2+(.4 if upper else 0)
    run = 8 if upper else 8.6
    if not upper:
        t = 5/run
        seat = base+4*(.48*t+.52*t*t)
        for x in (-width,width):
            yield 'purlin', block(x-.14,x+.14,seat-.3,seat,-9.86,9.86)
            for z in (-6,-2,2,6):
                yield 'strut', block(x-.15,x+.15,base,seat-.3,z-.15,z+.15)
    for s in (-1, 1):
        offset = 1.54 if upper else 1.8
        for d in (depth, depth+offset):
            yield from splice(width+.7, base-.4, s*d, dovetail=upper)
            t = (depth+5-d)/run
            seat = base+4*(.48*t+.52*t*t)
            span = depth+5-d
            yield 'purlin', block(-width-5+span, width+5-span, seat-.3, seat, s*d-.14,s*d+.14)
            for x in axes:
                yield 'strut', block(x-.15,x+.15,base+(.36 if upper and d == depth and abs(x)<10 else 0),seat-.3,s*d-.15,s*d+.15)
    yield from sori(width+5, depth+5, run, 4, base+.18, rows=16)
    if upper:
        for s in (-1,1):
            for x in range(-10,10,4):
                yield 'paper', block(x+.2,x+3.8,12.98,head,s*6-.08,s*6+.08)
            for z in range(-6,6,4):
                yield 'paper', block(s*10-.08,s*10+.08,12.98,head,z+.4,z+3.6)
        for x in (-6,-2,2,6):
            yield 'tie', block(x-.18,x+.18,base,base+.36,-6.2,6.2)
            for z in (-3,0,3):
                yield 'kingpost', block(x-.14,x+.14,base+.36,base+6.1-.8*abs(z),z-.14,z+.14)
        for z in (-3,0,3):
            y = base+6.1-.8*abs(z)
            yield 'ridgebeam', block(-7,7,y,y+.3,z-.14,z+.14)
        for s in (-1,1):
            for i in range(35):
                x = -7+i*.4
                for role, inset, h in [('taruki',.13,0), ('kawara',0,.18)]:
                    m = block(x+inset,x+.4-inset,base+6.4+h,base+6.58+h,min(0,s*3),max(0,s*3))
                    m.vertices[:,1] -= .8*s*m.vertices[:,2]
                    yield role, m
        yield 'ridge', block(-7.6,7.6,base+6.76,base+7.24,-.24,.24)


def members(opening=1.):
    yield from terrace()
    yield from screens(opening)
    yield from roof(False)
    yield from roof(True)
    for role, m in coffers():
        if role != 'carrier':
            m.vertices[:,2] *= 5.96/6
        yield role, m
