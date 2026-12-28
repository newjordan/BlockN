"""Rōkoku court: four-vessel clepsydra beneath the time bell. Y up, metres."""
from .garan import place
from .hakama_shoro import bonsho, striker, yoke, rod
from .kigumi import block, sori, tokyo
from .misogi import hall
from .uto import bored


def hanger(x):
    # The drop passes between twin girders. Two opposing wedges fill its
    # transverse eye and bear on the girder crowns at 16.4.
    eye = bored(-.16,.16,-1.25,.24,-.24,.24,0).apply_scale([2.5,2.5,1])
    yield 'drop', eye.apply_translation([x,16.5,0])
    for upper in (False,True):
        m = block(x-.1,x+.1,16.4,16.6,-1.15,1.15)
        v = m.vertices
        face = v[:,1] == (16.4 if upper else 16.6)
        v[face,1] = 16.5+.06*v[face,2]
        yield ('wedge' if upper else 'cotter'),m
    yield 'crossbar',block(x-.44,x+.44,13.1,13.375,-.8,.8)
    for side in (-1,1):
        yield 'cord',rod([x,11.6,.37*side],[x,13.1,.55*side],.05)


def gantry():
    yield from bonsho()
    yield from yoke()
    for role,m in striker():
        if role!='sling':
            yield role,m
    for x in (3.5,8):
        yield from hanger(x)
    for x in (-10,10):
        for z in (-1.65,1.65):
            yield 'standard',block(x-.5,x+.5,0,9.62,z-.5,z+.5)
        for z in (-6,6):
            yield 'column',block(x-.45,x+.45,0,18,z-.45,z+.45)
            yield from tokyo(x,18,z,z/6)
        yield 'bind',block(x-.34,x+.34,17,17.6,-5.55,5.55)
    for z in (-6.32,6.32):
        yield 'beam',block(-11,11,18.64,19,z-.25,z+.25)
    yield from sori(13,9,8.8,5,18.9,rows=14)
    yield 'ridge',block(-4.3,4.3,24.06,24.5,-.22,.22)


def clock(hour):
    """Prescribed constant inflow over one twelve-division cycle."""
    if not 0 <= hour <= 12:
        raise ValueError('hour outside filling cycle')
    level = 1.6+.25*hour
    for i,x in enumerate((-7.5,-2.5,2.5,7.5)):
        base = 9-2*i if i<3 else 1
        top = base+1.5 if i<3 else 5
        for dx in (-1.4,1.4):
            for z in (-1.4,1.4):
                yield 'leg',block(x+dx-.18,x+dx+.18,0,base-.25,z-.18,z+.18)
            yield 'bearer',block(x+dx-.2,x+dx+.2,base-.25,base,-2,2)
        yield 'pan',block(x-2,x+2,base,base+.12,-2,2)
        for z in (-2,1.88):
            yield 'copper',block(x-2,x+2,base+.12,top,z,z+.12)
        yield 'copper',block(x-2,x-1.88,base+.12,top,-1.88,1.88)
        if i==3:
            yield 'copper',block(x+1.88,x+2,base+.12,top,-1.88,1.88)
            yield 'water',block(x-1.88,x+1.88,base+.12,level,-1.88,1.88)
            continue
        # Split the lip around a real open weir; the jet lands inside the next pan.
        yield 'lip',block(x+1.88,x+2,base+.12,top-.4,-1.88,1.88)
        for z in (-1.88,.24):
            yield 'ear',block(x+1.88,x+2,top-.4,top,z,z+1.64)
        yield 'water',block(x-1.88,x+1.88,base+.12,top-.28,-1.88,1.88)
        yield 'spout',block(x+2,x+3.75,top-.5,top-.4,-.32,.32)
        for z in (-.32,.24):
            yield 'flange',block(x+2,x+3.75,top-.4,top-.1,z,z+.08)
        yield 'flow',block(x+1.88,x+3.75,top-.4,top-.28,-.24,.24)
        yield 'jet',block(x+3.75,x+3.87,level if i==2 else top-2.28,top-.28,-.24,.24)
    yield 'float',block(6.7,8.3,level,level+.2,-.8,.8)
    yield 'staff',block(7.4,7.6,level+.2,level+5,-.1,.1)
    yield 'pointer',block(7.35,8.64,level+5,level+5.1,-.12,.12)
    yield 'scale',block(8.65,9.2,5.15,10,-.15,.15)
    for z in (-.32,.12):
        yield "seat",block(7.18,9.5,5,5.15,z,z+.2)
    for x in (7.18,7.62):
        yield "guide",block(x,x+.2,5,5.15,-.12,.12)
    for j in range(49):
        y = 6.65+j/16
        yield 'hour' if j%4==0 else 'tick',block(8.65,9.16 if j%4==0 else 8.88,y-.014,y+.014,-.2,-.15)


def members(hour=7):
    yield 'ishi',block(-12,12,-1,0,-10,10)
    yield from place(clock(hour),0,-3.9)
    yield from gantry()
    for side in (-1,1):
        yield from place(hall(),24*side,0,2)
