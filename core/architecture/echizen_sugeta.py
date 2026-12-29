"""Imagined Echizen paper exchange. Y up, metres. Parallel swing links keep
bamboo moulds level as they rise from the vats; prescribed, not fluid dynamics.
"""
import numpy as np
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .mino import sleeve
from .woolhall import cut_stock

BAYS = range(-27,28,6)
H, DROP = 3.6, 2.45


def stock(draft=.038):
    """Two drift wedges driven from opposite sides through the fork and tenon."""
    X = [-.32,-.14,.14,.32]
    Y = [2.46,2.72,2.86,3.06]
    Z = [-.36,-.22,-.1,.1,.22,.36]
    def bore(j,k):
        return j==1 and k in (1,3)
    fork = cut_stock(X,[0,*Y],Z,lambda i,j,k: not j or i!=1 and not bore(j-1,k))
    tenon = cut_stock(X,Y+[3.24],Z,lambda i,j,k: j==3 or i==1 and not bore(j,k))
    for role,m in [('fork',fork),('tenon',tenon),
                   ('drift',block(-.5,.5,2.72,2.86,-.22,-.1)),
                   ('drift',block(-.5,.5,2.72,2.86,.1,.22))]:
        x,y,z = m.vertices.T
        mask = y==2.86
        y[mask] += draft*x[mask]*np.sign(z[mask])
        yield role,m
    yield 'pillow',sleeve(.64,.165,.36,False,True).apply_translation([0,H,0])


def links():
    yield 'shaft',block(-2.4,2.4,-.1,.1,-.1,.1)
    for s in (-1,1):
        x = s*1.3
        yield 'journal',sleeve(.64,.1,.16,True).apply_translation([s*2.04,0,0])
        yield 'socket',sleeve(.16,.1,.18,True,True).apply_translation([x,0,0])
        yield 'arm',block(x-.08,x+.08,-DROP+.14,-.18,-.07,.07)
        yield 'eye',sleeve(.16,.085,.14,False,True).apply_translation([x,-DROP,0])


def tray():
    for s in (-1,1):
        z = .62*s
        yield 'axle',block(-1.44,1.44,-.05,.05,z-.05,z+.05)
        for x in (-1.3,1.3):
            yield 'bush',sleeve(.16,.05,.08,True).apply_translation([x,0,z])
        yield 'rail',sleeve(2.32,.05,.1,True,True).apply_translation([0,0,z])
        x = s*1.1
        yield 'edge',block(x-.06,x+.06,-.1,.1,-.52,.52)
    for j in range(104):
        z = j*.01-.52
        yield 'bamboo',block(-1.04,1.04,-.06,-.035,z,z+.008)
    for x in np.linspace(-1,1,13):
        yield 'cord',block(x-.009,x+.009,-.07,-.06,-.52,.52)


def stations():
    for z in (-27,-19,19,27):
        for x in BAYS:
            yield np.array([x,H,z])


def moving():
    for p in stations():
        for z in (-.62,.62):
            for r,m in links():
                yield r,m.apply_translation(p+[0,0,z])
        for r,m in tray():
            yield r,m.apply_translation(p-[0,DROP,0])


def vat():
    yield 'base',block(-1.65,1.65,0,.25,-1.52,1.52)
    yield 'pulp',block(-1.53,1.53,.25,1.098,-1.4,1.4)
    for s in (-1,1):
        x,z = s*1.59,s*1.46
        yield 'vat',block(x-.06,x+.06,.25,1.23,-1.52,1.52)
        yield 'vat',block(-1.53,1.53,.25,1.23,z-.06,z+.06)
        for a in (-.62,.62):
            yield from place(stock(),2.04*s,a)


def hall(b,h):
    for x in range(-30,31,6):
        yield from place(wedged_bent(b-2,0,0,h),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,h,s*(b-2),s)
    for s in (-1,1):
        z = s*(b-2)
        yield 'plate',block(-32,32,h+.64,h+.94,z-.2,z+.2)
        for y in (h-4,h-1):
            yield 'nuki',block(-30,30,y-.18,y,z-.12,z+.12)
        for i in range(300):
            x = -30+i*.2
            yield 'renji',block(x,x+.07,h-4,h-1.18,z-.06,z+.06)
    yield from sori(33,b,b-.04,b*.68,h+.28,rows=b+3)
    yield 'ridge',block(b-33.1,33.1-b,h+.28+b*.68,h+.85+b*.68,-.24,.24)


def members():
    yield 'river',block(-38,38,-1.8,-1,-36,36)
    for z,b,h in [(-23,9,8),(0,13,17),(23,9,8)]:
        yield from place(hall(b,h),0,z)
        for i in range(165):
            x = -33+i*.4
            yield 'board',block(x,x+.4,-.26,0,z-b,z+b)
        for x in range(-30,31,6):
            for a in (-b+2,0,b-2):
                yield 'pile',block(x-.32,x+.32,-1.8,-.26,z+a-.32,z+a+.32)
    for x in BAYS:
        for s in (-1,1):
            yield 'bridge',block(x-1,x+1,-.24,0,s*13.5-.5,s*13.5+.5)
    for z in (-9,-6,-3,3,6,9):
        for x in range(-30,31,6):
            yield 'mast',block(x-.13,x+.13,0,15,z-.13,z+.13)
        for j in range(8):
            y = 2+j*1.8
            yield 'pole',block(-30,30,y,y+.1,z-.08,z+.08)
            for x in BAYS:
                for a in (-2,-1,0,1,2):
                    yield 'paper',block(x+a-.43,x+a+.43,y-1.55,y,z-.014,z+.014)
    for x,_,z in stations():
        yield from place(vat(),x,z)
    yield from moving()
