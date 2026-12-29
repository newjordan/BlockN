"""Matsue drum procession study. Six opening stair fans on a lake rotunda."""
from math import tau, tan, sqrt
from .aizu_spiral import eaves
from .hida_school import rotation, sector
from .kigumi import block
from .woolhall import cut_stock

STEP = tau/36
RISE = .22


def leaf():
    """Octagonal eye in a continuous tapered hinoki leaf."""
    grid = [-.72,-.38,0,.38,.72]
    m = cut_stock(grid+[4,11,13],[0,RISE],grid,
                  lambda i,j,k: not (i in (1,2) and k in (1,2)))
    for p in m.vertices:
        x,y,z = p
        if abs(x)==abs(z)==.38:
            p[::2] /= sqrt(2)
        if x>=4:
            p[2] *= x*tan(STEP/2)/.72
    return m


def spindle():
    # Octagon, square cross mortise above the stack, removable retaining bar.
    w = .32*(sqrt(2)-1)
    grid = [-.32,-w,w,.32]
    m = cut_stock(grid,[-.6,1.98,2.16,2.42],[-.32,0,.32],
                  lambda i,j,k: (i,j)!=(1,1))
    for p in m.vertices:
        x,y,z = p
        if abs(x)==.32:
            p[2] *= w/.32
    yield 'axle',m
    yield 'key',block(-w,w,1.98,2.16,-1.1,1.1)


def fan(opening=1):
    if not 0<=opening<=1:
        raise ValueError('opening fraction')
    yield from spindle()
    blank = leaf()
    for i in range(9):
        m = blank.copy().apply_transform(rotation((i-4)*STEP*opening))
        yield ('leaf' if i%2 else 'ochre'),m.apply_translation([0,i*RISE,0])


def drum():
    for i in range(48):
        a,b = i*tau/48,(i+1)*tau/48
        for h in (0,1.3):
            m = sector(1.3,1.42,h,1.3,a,b)
            for p in m.vertices:
                p[::2] *= 1+.15*min(p[1],2.6-p[1])
            yield 'stave',m
        yield 'skin',sector(.01,1.44,2.6,.08,a,b)
        yield 'gold',sector(1.7,1.77,1.22,.16,a,b)


def members(opening=1):
    for i in range(6):
        rot = rotation(i*tau/6)
        for role,m in fan(opening):
            yield role,m.apply_translation([17,5,0]).apply_transform(rot)
        yield 'pile',block(16.2,17.8,-1,4.4,-.8,.8).apply_transform(rot)
        seat = cut_stock([16,16.68,17.32,17.8],[4.4,5],[-.8,-.32,.32,.8],
                         lambda i,j,k: (i,k)!=(1,1))
        yield 'seat',seat.apply_transform(rot)
        # Fixed approach behind the heel, one rise below the lowest tread.
        yield 'landing',block(14,16,4.4,5,-1,1).apply_transform(rot)
    yield 'shinbashira',block(-.68,.68,-1,56,-.68,.68)
    for j in range(8):
        h = 5*j+5
        for i in range(6):
            for role,m in drum():
                yield role,m.apply_translation([6,h,0]).apply_transform(rotation(i*tau/6))
        for i in range(48):
            a,b = i*tau/48,(i+1)*tau/48
            if not j:
                yield 'ishi',sector(.68,14,-1,.8,a,b)
                for r in (3,9,13.4):
                    yield 'post',sector(r-.23,r+.23,-.2,44.2 if r<10 else 9.2,a-.18/r,a+.18/r)
            yield 'nuki',sector(.67,14 if not j else 10,h-.75,.5,a-.018,a+.018)
            for k in range(5):
                q = a+k*tau/240
                yield 'board',sector(.68,14 if not j else 10,h-.25,.25,q,q+tau/240)
                if i%8 not in (0,7):
                    yield 'renji',sector(9.3,9.42,h,3.7,q,q+.009)
                    yield 'paper',sector(9.25,9.3,h,3.7,q,q+tau/240)
            yield 'bracket',sector(8.5,11.2,h+3.7,.38,a-.019,a+.019)
            yield 'masu',sector(10.3,11,h+4.08,.38,a-.035,a+.035)
            yield 'lamp',sector(9.55,9.95,h+2.6,1.1,a-.026,a+.026)
            for r in (3,9):
                yield 'tie',sector(r-.25,r+.25,h+3.32,.38,a,b)
        if j<7:
            yield from eaves(9.3,15 if not j else 12.8,h+5.45,-.45,240)
    yield from eaves(.66,14,49.1,-.46,288)
    for i in range(11):
        r = 2-.14*i
        yield 'gold',block(-r,r,49.1+.54*i,49.38+.54*i,-r,r)
