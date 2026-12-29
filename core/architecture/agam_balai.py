"""Agam council green, West Sumatra. Splayed trestles beneath seven gonjong roofs."""
import numpy as np
from .istano import panel
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def trestle(drop):
    """Opposed inclined through mortises, with transverse rectangular pegs.

    Move only the mortise arrises in the headstock; its outside stays square.
    The same shear carries the tenon, bore and peg into the inclined frame.
    """
    ys = [0,.27,.45,.72]
    zs = [-1.45,-.92,-.81,-.63,-.52,.52,.63,.81,.92,1.45]
    cap = cut_stock([-.5,-.23,.23,.5],ys,zs,lambda i,j,k: not (
        i==1 and k in (1,2,3,5,6,7) or j==1 and k in (2,6)))
    def incline(m):
        _,y,z = m.vertices.T
        z[:] -= np.where(abs(z)<1.4,np.sign(z)*y*2.1/drop,0)
        return m
    yield 'head',incline(cap)
    for s in (-1,1):
        leg = cut_stock([-.34,-.23,.23,.34],[-drop,*ys,1],
                        [-.31,-.2,-.09,.09,.2,.31],lambda i,j,k:
                        j==0 or i==1 and 1<=k<=3 and (j,k)!=(2,2))
        yield 'leg',incline(leg.apply_translation([0,0,s*.72]))
        yield 'peg',incline(cut_stock([-.79,-.5,-.23,.23,.5,.79],[.27,.45],
                                        [s*.72-.09,s*.72+.09],lambda i,j,k: True))


def ridge(x):
    return 19+15*(x/16)**6


def canopy():
    for i in range(-64,64):
        x = (i+_U)/4
        y = ridge(x)
        for role,h,d in [('spine',-.42,.42),('crest',.17,.29)]:
            yield role,solid(np.column_stack((x,y+h+d*_V,.4*_W-.2)))
        for j in range(-16,16):
            z = (j+_W)/2
            v = abs(z)/8
            top = 12+(y-12)*(1-v)**1.65+2*v*(x/16)**6
            yield ('ijuk','fibre','slate','ijuk')[i%4],solid(np.column_stack((x,top+.17*_V,z)))
            if i%4==0 or i==63:
                yield 'rib',solid(np.column_stack((x,top-.24+.24*_V,z)))
            if i in (-64,63):
                yield 'binding',solid(np.column_stack((x,top-.49+.25*_V,z)))
    for s in (-1,1):
        r = .19-.17*_V
        yield 'horn',solid(np.column_stack((s*(16+1.1*_V)+r*(2*_U-1),34.46+3*_V,r*(2*_W-1))))


def hall():
    yield from canopy()
    for x in range(-14,15,4):
        for z in (-6,-2,2,6):
            yield 'ishi',block(x-.56,x+.56,0,.42,z-.56,z+.56)
            yield 'stilt',block(x-.26,x+.26,.42,3.3,z-.26,z+.26)
            yield 'pillar',block(x-.21,x+.21,4,10.9,z-.21,z+.21)
            for h in (1,2.8,4,9.9,10.35):
                yield 'gilt',block(x-.3,x+.3,h,h+.15,z-.3,z+.3)
        yield 'bearer',block(x-.25,x+.25,3.3,3.84,-6.6,6.6)
        yield 'tie',block(x-.37,x+.37,10.9,11.5,-7.9,7.9)
        seat = ridge(x)-7
        # Keep the central trestles low enough to fit below the saddle.
        seat = max(16,seat)
        for role,m in trestle(seat-11.5):
            yield role,m.apply_translation([x,seat,0])
        xx = x+.4*_U-.2
        high = ridge(x)+np.where(xx<x,4*(ridge(x)-ridge(x-.25)),4*(ridge(x+.25)-ridge(x)))*(xx-x)
        yield 'king',solid(np.column_stack((xx,seat+.72+(high-.42-seat-.72)*_V,.08*_W-.04)))
    for j in range(48):
        yield 'board',block(-14.4,14.4,3.84,4,j/4-6,j/4-5.75)
    for s in (-1,1):
        for x in range(-12,13,4):
            if s>0 or x:
                yield from panel(x,s*6,4,10.9,s)
        for j in range(48):
            yield 'lacquer',block(14*s-.08,14*s+.08,4,10.9,j/4-6,j/4-5.75)
        for z in (-6,-2,2,6):
            if s>0:
                yield 'plate',block(-15,15,11.5,11.94,z-.16,z+.16)
            for j in range(16):
                yield 'mat',block(2*s-.8,2*s+.8,4,4.09,z*.75+j*.18-.8,z*.75+j*.18-.63)
        for i in range(20):
            yield 'rail',block(1.72*s-.08,1.72*s+.08,4.8-i*.2,5-i*.2,-6.32-i*.32,-6-i*.32)
            yield 'pale',block(1.72*s-.06,1.72*s+.06,4-i*.2,4.8-i*.2,-6.22-i*.32,-6.1-i*.32)
    for i in range(20):
        yield 'tread',block(-1.8,1.8,3.8-i*.2,4-i*.2,-6.32-i*.32,-6-i*.32)


def members():
    stock = list(hall())
    for x,z in [(0,26)]+[(s*38,z) for s in (-1,1) for z in (-26,0,26)]:
        for role,m in stock:
            yield role,m.copy().apply_translation([x,0,z])
