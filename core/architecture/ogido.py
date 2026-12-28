"""Ōgi-dō: five folding-fan tribunes around a raised preaching pavilion (Y up)."""
from math import pi
from . import yumedono
from .kaidanin import fan
from .kigumi import block, wedged_bent
from .kyozo import turn
from .uto import bored
from .yumedono import sector, drum


def split(x):
    """Flared through mortise; drive the spreader inward from the eave end."""
    post = bored(-.48,.48,-16,1.6,-.5,.5,0)
    v = post.vertices
    hole = abs(v[:,0])<.1
    v[hole,0] *= 6-2*v[hole,2]
    v[hole,1] *= 7
    origin = [x,16,-41]
    yield 'receiver',post.apply_translation(origin)
    yield 'shoulder',block(-.37,.37,-.42,.42,.5,20.5).apply_translation(origin)
    for sign in (-1,1):
        leaf = block(*sorted((sign*.03,sign*.2)),-.28,.28,-.76,.5)
        leaf.vertices[:,0] += sign*.08*(.5-leaf.vertices[:,2])
        yield 'prong',leaf.apply_translation(origin)
    key = block(-.03,.03,-.28,.28,-.97,.5)
    key.vertices[:,0] *= 1+.08*(.5-key.vertices[:,2])/.03
    yield 'spreader',key.apply_translation(origin)


def tribune():
    # Three risers per bench row. The middle aisle widens with radius.
    for j in range(20):
        r,h = 20+j,.48*(j+1)
        for k in range(3):
            yield 'tread',sector(r+k/3,r+(k+1)/3,0,h-.32+.16*k,-.09,.09)
        for s in (-1,1):
            for i in range(15):
                edges = sorted((s*(.09+i*.06),s*(.15+i*.06)))
                yield 'board',sector(r,r+1,h-.12,h,*edges)
                yield 'mat' if (i+j)%2 else 'straw',sector(r+.05,r+.95,h,h+.04,*edges)
            for i in range(6):
                a,b = sorted((s*(.1+i*.17),s*(.12+i*.17)))
                yield 'joist',sector(r,r+1,h-.32,h-.12,a,b)
                yield 'stool',sector(r+.39,r+.61,0,h-.32,a,b)
            for p in (.15,.85):
                yield 'railpost',sector(r+p-.05,r+p+.05,h,h+1,*sorted((s*.96,s*.98)))
            yield 'rail',sector(r,r+1,h+1,h+1.12,*sorted((s*.956,s*.984)))
    for j in range(32):
        y = -.48*j
        for i in range(14):
            yield 'ishi',sector(16,43+j*.29,y-.48,y,i/7-1,(i+1)/7-1)
    yield 'landing',sector(40,40.5,9.32,9.6)
    for x in (-6,-3,3,6):
        yield from split(x)
        yield 'corbel',block(x-.2,x+.2,9,9.32,-40.5,-40)
        yield 'shelf',block(x-.17,x+.17,8.4,8.72,-42.2,-41.5)
    # Front bent stands in the apron, with a short overhang to catch the ties.
    yield from wedged_bent(6,-19.5,0,15)
    yield 'lintel',sector(19.1,21,15,15.58)
    yield 'tieplate',sector(40.5,41.5,17.6,18)
    for r in (21,25,29,33,37,41,45):
        top = 18+9*((46-r)/28)**2
        if r<41:
            for x in (-6,-3,3,6):
                yield 'strut',block(x-.22,x+.22,16.42,top-.38,-r-.22,-r+.22)
        if r==45:
            for x in (-6,-3,3,6):
                yield 'outrigger',block(x-.17,x+.17,17.22,17.60,-45.2,-41.48)
                yield 'shim',block(x-.17,x+.17,17.6,top-.38,-45.2,-44.8)
        beam = sector(r-.2,r+.2,18 if r==41 else top-.38,top)
        v = beam.vertices
        crown = v[:,1]>top-.001
        z = v[crown,2]+r
        v[crown,1] += 9*(2*(46-r)*z+abs(z))/28**2
        yield 'purlin',beam
    yield from fan(18,46,18,9,28,80,'kawara')
    yield 'fascia',sector(45.85,46,17.62,18.32)
    yield 'ridge',sector(17.85,18,26.8,27.48)
    for i in range(48):
        a = i/24-1
        yield 'paper',sector(42,42.05,9,16,a,a+1/24)
        yield 'lath',sector(42.05,42.15,9,16,a,a+.006)
    yield 'sill',sector(41.5,42.2,8.72,9)
    yield 'rail',sector(41.5,42.2,16,16.22)


def members():
    for i in range(-2,3):
        yield from turn(tribune(),i*pi/4)
    yield 'core',drum(16,-15.36,0)
    for j in range(12):
        yield 'step',drum(16-j*.3,j*.2,j*.2+.2)
    for role,m in yumedono.members():
        yield role,m.apply_scale([1.01,1.65,1.01]).apply_translation([0,2.4,0])
