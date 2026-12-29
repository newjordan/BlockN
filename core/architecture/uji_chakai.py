"""Uji Chakai — speculative river tournament, three stepped mill galleries.
Y up, metres. Overscale demonstration querns; driven rotation, no grain model.
"""
import numpy as np
from .kigumi import block, sori, tokyo, wedged_bent
from .bonsho import rod
from .mino import sleeve
from .garan import place
from .woolhall import cut_stock


TIERS = [(32,-16,0,7),(40,0,4,16),(32,16,0,7)]


def ring(y,h,a,b,square=False):
    m = sleeve(h,a,b,square)
    m.vertices[:] = m.vertices[:,[2,0,1]]
    return m.apply_translation([0,y+h/2,0])


def stock(draft=.04):
    """Drop a headed spindle through the slab; drive one sloping cotter under it."""
    grid = [-1.35,-.21,-.14,-.07,.07,.14,.21,1.35]
    Y = [.34,.55,.71,.98,1.1]
    def spindle(i,j,k):
        return (j==3 and 1<=i<=5 and 1<=k<=5) or (2<=i<=4 and 2<=k<=4 and not (j==1 and k==3))
    for role,m in [('table',cut_stock(grid,Y,grid,lambda i,j,k:j==2 and not spindle(i,j,k))),
                   ('spindle',cut_stock(grid,Y,grid,spindle)),
                   ('cotter',block(-.66,.66,.55,.71,-.07,.07))]:
        x,y,z = m.vertices.T
        low = y==.55
        y[low] += draft*x[low]
        yield role,m
    yield 'pin',rod([0,1.1,0],[0,2,0],.122)
    yield 'bed',ring(.98,.38,.21,1,True)
    yield 'tea',ring(1.36,.02,.15,.99)
    for x in (-1,1):
        for z in (-1,1):
            yield 'leg',block(x-.13,x+.13,0,.71,z-.13,z+.13)


def runner():
    yield 'runner',ring(1.38,.47,.13,.97)
    yield 'grip',rod([.75,1.85,0],[.75,2.47,0],.065)
    yield 'lip',ring(1.85,.15,.28,.34)
    for j in range(1,32):
        a = j*np.pi/16
        yield 'leaf' if j%2 else 'gold',rod(*([r*np.cos(a+d),1.87,r*np.sin(a+d)]
                                               for r,d in ((.37,0),(.91,.21))),.02)


def pivots():
    for a,z,y,h in TIERS:
        for x in range(2-a,a,4):
            for s in (-1,1):
                yield np.array([x,y,z+s*2.5],float),np.array([0,s,0])


def moving():
    for p,_ in pivots():
        for r,m in runner():
            yield r,m.apply_translation(p)


def members():
    yield 'river',block(-52,52,-6,-5,-32,32)
    for a,z,y,h in TIERS:
        for i in range(-4*a-8,4*a+8):
            yield 'deck',block(i/4,i/4+.25,y-.24,y,z-8,z+8)
        for x in range(-a,a+1,4):
            yield from place(wedged_bent(6,0,y,h),x,z,1)
            yield 'tie',block(x-.23,x+.23,y-.72,y-.24,z-8,z+8)
            for s in (-1,1):
                c = z+s*6
                yield 'pile',block(x-.32,x+.32,-5,y-.72,c-.32,c+.32)
                yield from tokyo(x,h,c,s)
                for t in (-1,1):
                    yield 'brace',rod([x,y-3,c],[x,y-.53,c-2*t],.16)
        for s in (-1,1):
            c = z+s*6
            yield 'plate',block(-a,a,h+.64,h+.89,c-.16,c+.16)
            for v in (y+.42,y+1.12,h-1.85,h-.8):
                limit = 36 if y and v<6 else a
                yield 'rail',block(-limit,limit,v,v+.11,c-.08,c+.08)
            for i in range(-5*a,5*a):
                if abs(i)%20 not in (0,1,19):
                    if not y or abs(i)<180:
                        yield 'renji',block(i/5,i/5+.06,y,y+1.12,c-.05,c+.05)
                    yield 'gold',block(i/5,i/5+.06,h-1.74,h-.8,c-.05,c+.05)
        for r,m in sori(a+2,7.96,7.94,5,h+.36,rows=14):
            yield r,m.apply_translation([0,0,z])
        yield 'ridge',block(5-a,a-5,h+5.36,h+5.94,z-.28,z+.28)
    # Access from both outer decks onto ends of the upper promenade.
    for s in (-1,1):
        for t in (-1,1):
            yield 'landing',block(s*37-3,s*37+3,-.24,0,t*14-6,t*14+6)
            for b in (10,18):
                yield 'pile',block(s*38-.32,s*38+.32,-5,-.24,t*b-.32,t*b+.32)
            for j in range(20):
                b = t*(15.8-.4*j)
                yield 'step',block(s*38-1.6,s*38+1.6,0,(j+1)/5,b-.2,b+.2)
    for p,_ in pivots():
        for r,m in stock():
            yield r,m.apply_translation(p)
    yield from moving()
