"""San — a fictional Dong song court of three fir drum towers. Y up, metres."""
from math import pi
import numpy as np
from .dong import drum
from .huanghe import turn
from .kigumi import solid, _U, _V, _W
from .woolhall import block, cut_stock
from .yumedono import SPLAY, sector


HEIGHTS = tuple(8+4*i for i in range(9))


def frame(levels=HEIGHTS, w=.08):
    """Unspliced masts; a 160 mm web separates orthogonal through slots.
    Twin vertical dogs draw each beam against opposite faces of each mast.
    """
    if not .05 <= w <= .11:
        raise ValueError('dog half width')
    ys = [0]+[y+d for y in levels for d in (0,.44,.6,1.04)]+[levels[-1]+1.34]
    for x in (-1.9,1.9):
        for z in (-1.9,1.9):
            yield 'mast',cut_stock([x-.42,x-.18,x+.18,x+.42],ys,
                [z-.42,z-.18,z+.18,z+.42],lambda i,j,k:
                not (j%4==1 and k==1 or j%4==3 and i==1))
    for y in levels:
        for axis in range(2):
            for z in (-1.9,1.9):
                dogs = [x+s*(.42+w) for x in (-1.9,1.9) for s in (-1,1)]
                ends = [-5.6]+[x+d for x in dogs for d in (-w,w)]+[5.6]
                beam = cut_stock(ends,[0,.44],[z-.18,z-w,z+w,z+.18],
                                 lambda i,j,k: not (i%2 and k==1))
                parts = [('warp' if not axis else 'weft',beam)]
                parts.extend(('dog',block(x-w,x+w,-.12,.56,z-w,z+w)) for x in dogs)
                yield from turn(parts,axis*pi/2,y+.6*axis)
                for s in (-1,1):
                    a = s*5.12
                    yield from turn([('shoe',block(a-.32,a+.32,.44,1.34-.6*axis,z-.21,z+.21))],axis*pi/2,y+.6*axis)


def gallery(j,top):
    # Ring carries inner walkway and a band of singing benches.
    yield 'ring',sector(4.88,5.34,1.34,1.74)
    for i in range(24):
        a,b = i/12-1,(i+1)/12-1
        yield 'board',sector(3.6,6.12,1.74,1.9,a,b)
        yield 'red',sector(5.88,6,1.9,2.76,a,a+.034)
        if i%3==0:
            yield 'gold',sector(5.86,6.02,2.17,2.36,a,a+.034)
    yield 'rail',sector(5.84,6.04,2.76,2.9)
    yield 'bench',sector(4.68,5.13,2.26,2.42)
    for s in (-1,1):
        yield 'leg',sector(4.72,5.1,1.9,2.26,s*.62-.06,s*.62+.06)
        yield 'post',sector(4.21,4.61,1.9,3.18,s*.65-.11,s*.65+.11)
    yield 'red',sector(4.16,4.66,3.18,3.42)
    e = 11.8 if not j else 9.8-.33*j
    start = .16 if top else 3.62
    stops = np.r_[np.linspace(start,4.16,4),np.linspace(4.66,e,5)]
    def panel(u,r,d):
        rise = .16*np.maximum(4.66-r,0)**2 + .82*u**6*((r-4.66).clip(0)/(e-4.66))**2
        return solid(np.column_stack((r*SPLAY*u,3.62+rise+d,-r)))
    for i in range(20):
        u = (i+_U)/10-1
        for a,b in zip(stops,stops[1:]):
            r = b-(b-a)*_W
            yield 'kawara',panel(u,r,.12*_V)
            if i%2==0:
                yield 'rib',panel(u+(.5-_U)*.052,r,.2*(_V-1))
            if i in (0,19):
                yield 'gold',panel(u,r,.12+.14*_V)
        yield 'red',panel(u,e-.12*_W,.26*(_V-1))


def tower(n):
    levels = HEIGHTS[:n]
    yield from frame(levels)
    yield from drum()
    for x in (-1.7,1.7):
        yield 'sling',block(x-.12,x+.12,7.24,8.6,-.11,.11)
    for k in range(8):
        angle = k*pi/4
        yield from turn([('ishi',sector(.01,12,-.44,0))],angle)
        for j,y in enumerate(levels):
            yield from turn(gallery(j,j==n-1),angle,y)
        for i in range(4):
            yield from turn([('gold',sector(.12,.79-.15*i,6.8+.51*i,7+.51*i))],angle,levels[-1])
    for x in (-1.9,1.9):
        yield 'cap',block(x-.26,x+.26,levels[-1]+1.34,levels[-1]+1.72,-2.3,2.3)
    h = levels[-1]
    yield 'bridge',block(-2.18,2.18,h+1.72,h+2.1,-.24,.24)
    yield 'gold',block(-.16,.16,h+2.1,h+9,-.16,.16)


def members():
    yield from tower(9)
    for s in (-1,1):
        for role,m in tower(3):
            yield role,m.apply_scale(.74).apply_translation((22*s,-.1144,-7))
    for i in range(64):
        yield 'ishi',block(i-32,i-31,-.9,-.44,-18,14)
