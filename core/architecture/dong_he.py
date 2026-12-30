"""He — imagined Dong confluence. Three covered roads meet at a song court.
Metres, Y up. Each fir basket is bound across all five lanes by sliding splines.
"""
from math import pi, sqrt
import numpy as np
from .dong_san import tower
from .garan import place
from .huanghe import turn
from .kigumi import block, solid, _U, _V, _W
from .sanjiang_yu import LANES, pier
from .woolhall import cut_stock


LENGTHS = (4,5.4,6.8,8.2,9.6,11)


def basket(flare=.15):
    """Opposed fan cuts on consecutive courses form a continuous bowtie way.
    Only the buried ends widen; assemble by feeding the key from the river side.
    """
    if not 0 < flare < .24:
        raise ValueError('fan flare')
    for i,end in enumerate(LENGTHS):
        foot = 1.2*i
        below = LENGTHS[i-1]-1 if i else None
        above = end-1 if i<5 else None
        seats = sorted(s*r for r in (below,above) if r for s in (-1,1))
        xs = [-end,*[x+d for x in seats for d in (-.18,.18)],end]
        def keep(j,k,l):
            if j%2==0:
                return True
            r = abs(seats[j//2])
            return not (k==0 and r==below or k==2 and r==above)
        arm = cut_stock(xs,[0,.3,.9,1.2],[-.42,.42],keep)
        x,y,z = arm.vertices.T
        for c in seats:
            mask = (abs(x-c)<.2)&np.isclose(y,.3 if abs(c)==below else .9)
            x[mask] += np.sign(x[mask]-c)*flare
        for lane in LANES:
            yield 'fir' if i%2 else 'cedar',arm.copy().apply_translation((0,foot,lane))
        if above:
            for s in (-1,1):
                key = cut_stock([-.18,.18],[-.3,0,.3],[-4.8,4.8],lambda *_: True)
                x,y,z = key.vertices.T
                x += np.sign(x)*flare*abs(y)/.3
                yield 'butterfly',key.apply_translation((s*above,foot+1.2,0))


def road():
    for station in (22,46,70):
        for j in range(7):
            w = 4.6-.1*j
            yield 'ishi',block(station-w,station+w,.36*j,.36*(j+1),-4.5,4.5)
        yield from place(turn(basket(),0,2.52),station,0)
        for lane in LANES:
            yield 'girder',block(station-12,station+12,9.72,10.08,lane-.42,lane+.42)
    # Retain the octagonal lantern and suspended drum, not its original substructure.
    for role,m in pier(3):
        if role not in ('ishi','comb','arm','lock'):
            yield role,m.apply_translation((46,0,0))
    for i in range(240):
        x = 10+.3*i
        yield 'deck',block(x,x+.3,10.08,10.22,-4.5,4.5)
        for s in (-1,1):
            z = 4.32*s
            yield 'red',block(x,x+.1,10.22,11.5,z-.08,z+.08)
            if i%10==0:
                yield 'gold',block(x,x+3,11.5,11.64,z-.12,z+.12)
            if abs(x+.15-46)<3:
                continue
            for j in range(6):
                a,b = sorted([s*.85*j,s*.85*(j+1)])
                m = block(x,x+.3,14.4,14.55,a,b)
                m.vertices[:,1] += .5*(3.8-abs(m.vertices[:,2]))
                yield 'kawara',m
    for x in range(10,83,3):
        if x==46:
            continue
        for s in (-1,1):
            z = s*3.8
            yield 'post',block(x-.2,x+.2,10.22,14,z-.2,z+.2)
            for d in (-1,1):
                if x+d<10 or x+d>82:
                    continue
                m = block(x-.1,x+.1,12.4,14,z-.11,z+.11)
                m.vertices[:,0] += d*(.3+1.03*_V)
                yield 'brace',m
        yield 'tie',block(x-.14,x+.14,14,14.4,-3.8,3.8)
        yield 'king',block(x-.1,x+.1,14.4,16.25,-.1,.1)
    for a,b in ((10,43),(49,82)):
        for s in (-1,1):
            z = s*3.95
            yield 'plate',block(a,b,14,14.4,z-.15,z+.15)


def court(closed):
    def wedge(a,b,y,h,u=-1,v=1):
        r = a+(b-a)*_U
        return solid(np.column_stack((r,y+h*_V,r*(u+(v-u)*_W)/sqrt(3))))
    for j in range(18):
        yield 'ishi',wedge(.01,10, .56*j,.56)
    for i in range(40):
        yield 'board',wedge(.01,10,10.08,.14,i/20-1,(i+1)/20-1)
    if closed:
        for i in range(40):
            yield 'red',wedge(9.6,9.8,10.22,1.28,i/20-1,i/20-.98)
        yield 'gold',wedge(9.55,9.85,11.5,.14)


def members():
    for i in range(6):
        yield from turn(court(i%2),i*pi/3)
        if not i%2:
            yield from turn(road(),i*pi/3)
    for role,m in turn(tower(5),0,10.22):
        if role!='ishi':
            yield role,m
