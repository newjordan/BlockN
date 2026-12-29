"""Furukawa festival lift courts, speculative hinoki carpentry. Y up, metres."""
import numpy as np
from .kigumi import block, sori
from .tokushima_awa import canopy
from .woolhall import cut_stock


LEVELS = (2, 3.5, 5, 6.5, 8)


def fork(stage, draw=0):
    """Indexed pair of sockets. Draw both wedges toward +Z before unloading tines."""
    if stage not in range(len(LEVELS)) or not 0 <= draw <= 1.6:
        raise ValueError('outside rack')
    h = LEVELS[stage]
    cuts = [a+d for a in LEVELS for d in (-.24,.6)]
    for x in (-2,2):
        rack = cut_stock([x-.5,x-.22,x+.22,x+.5],[.4,*cuts,11],[-.5,.5],
                         lambda i,j,k: i!=1 or not j%2)
        v = rack.vertices
        seat = np.isin(v[:,1],cuts[::2])
        v[seat,1] -= .14*v[seat,2]
        yield 'rack',rack
        yield 'tine',block(x-.22,x+.22,h,h+.6,-1,7.4)
        key = block(x-.22,x+.22,h-.24,h,-.88,.88)
        v = key.vertices
        bottom = v[:,1]<h
        v[bottom,1] -= .14*v[bottom,2]
        yield 'kusabi',key.apply_translation([0,0,draw])
    yield 'heel',block(-2.22,2.22,h,h+.6,-1.4,-1)


def float_house(h):
    for z in (-2,2):
        yield 'runner',block(-3,3,h+.6,h+.95,z-.2,z+.2)
    for j in range(-10,10):
        yield 'board',block(.3*j,.3*j+.298,h+.95,h+1.15,-3,3)
    for s in (-1,1):
        x = 2.3*s
        for z in (-2.3,2.3):
            yield 'red',block(x-.15,x+.15,h+1.15,h+6.2,z-.15,z+.15)
        yield 'lintel',block(x-.22,x+.22,h+6.2,h+6.55,-3,3)
        yield 'gold',block(-2.9,2.9,h+6.55,h+6.85,x-.2,x+.2)
        yield "seat",block(-2.3,2.3,h+6.85,h+7.22,x-.1,x+.1)
    for side in range(4):
        for j in range(-5,6):
            x = j*.39
            for role,m in [('renji',block(x-.04,x+.04,h+1.15,h+2.4,2.7,2.8)),
                           ('cord',block(x-.02,x+.02,h+5.55,h+6.55,2.26,2.34)),
                           ('paper' if j%2 else 'gold',block(x-.17,x+.17,h+4.8,h+5.55,2.13,2.47))]:
                for _ in range(side):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[-1,1]
                yield role,m
        rail = block(-2.8,2.8,h+2.4,h+2.55,2.65,2.85)
        for _ in range(side):
            rail.vertices[:,[0,2]] = rail.vertices[:,[2,0]]*[-1,1]
        yield 'red',rail
    for role,m in sori(3.6,3.5,3.4,2,h+7,4):
        yield 'copper' if role=='kawara' else role,m
    for j,r in enumerate((.35,.19,.32,.22,.13,.07)):
        yield 'gold',block(-r,r,h+9+.24*j,h+9.24+.24*j,-r,r)


def hall(rank):
    h = 19+3*rank
    yield from canopy(h)
    for i in range(-22,22):
        yield 'board',block(i*.5,i*.5+.497,-.34,0,-11,11)
    for s in (-1,1):
        for row,z in enumerate((-8,1)):
            stage = rank+1-row
            x = s*4.6
            yield 'ishi',block(x-3,x+3,0,.4,z-.85,z+.85)
            for role,m in fork(stage):
                yield role,m.apply_translation([x,0,z])
            yield 'nuki',block(x-3,x+3,11,11.4,z-.3,z+.3)
            for role,m in float_house(LEVELS[stage]):
                yield role,m.apply_translation([x,0,z+4])
        for j in range(1,4):
            z = -10+j*5
            yield 'hashira',block(s*10-.32,s*10+.32,.5,h,z-.32,z+.32)
            yield 'ishi',block(s*10-.6,s*10+.6,0,.5,z-.6,z+.6)
        for z in range(-10,10,5):
            yield 'paper',block(s*10-.04,s*10+.04,.5,h-1,z+.32,z+4.68)
            for k in range(14):
                a = z+.45+.31*k
                yield 'renji',block(s*10-.1,s*10+.1,.5,h-1,a,a+.055)
    yield 'plate',block(-10.3,10.3,h,h+.5,-.28,.28)


def members():
    for i in range(-3,4):
        rank = 3-abs(i)
        for role,m in hall(rank):
            yield role,m.apply_translation([29*i,0,-7*rank])
