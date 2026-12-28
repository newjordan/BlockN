"""Matsushima oyster crown: an imagined nine-port festival ring. Y up, metres."""
from math import asin, cos, sin, tau
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block, sori, wedged_bent, tokyo
from .tenshukaku import stair
from .woolhall import cut_stock


def bearing(offset, travel=.42):
    """Sliding hinoki journals with outboard retaining rings; shaft along X."""
    yield 'shaft',block(-1.5,1.5,-.12,.12,offset-.12,offset+.12)
    for s in (-1,1):
        x = 1.8*s
        yield 'slot',cut_stock([x-.2,x+.2],[-.5,-.2,.2,.5],
            [-travel-.5,-travel-.2,travel+.2,travel+.5],lambda i,j,k: j!=1 or k!=1)
        yield 'journal',rod((1.5*s,0,offset),(2.04*s,0,offset),.2)
        yield 'stop',rod((2.04*s,0,offset),(2.2*s,0,offset),.32)


def gangway(drop):
    if not 1<=drop<=5:
        raise ValueError('outside tidal range')
    angle = -asin(drop/16)
    tilt = rotation_matrix(angle,[1,0,0])
    # Square through-shaft turns with both stringers, round ends run in fixed slots.
    for end in (0,-16):
        fixed = end*cos(angle)
        base = -15.58 if end else 0
        height = -drop if end else 0
        for role,m in bearing(fixed-base,.42 if end else 0):
            if role=='shaft':
                yield role,m.apply_translation([0,0,end-fixed+base]).apply_transform(tilt)
            else:
                yield role,m.apply_translation([0,height,base])
    for s in (-1,1):
        x = 1.34*s
        beam = cut_stock([x-.16,x+.16],[-.28,-.12,.12,.28],
                         [-16.35,-16.12,-15.88,-.12,.12,.35],lambda i,j,k: j!=1 or k%2==0)
        yield 'stringer',beam.apply_transform(tilt)
        for i in range(17):
            yield 'baluster',block(x-.05,x+.05,.4,1.4,-i-.05,-i+.05).apply_transform(tilt)
        yield 'rail',block(x-.08,x+.08,1.4,1.55,-16.2,.2).apply_transform(tilt)
    for j in range(66):
        z = .25-j*.25
        yield 'tread',block(-1.5,1.5,.28,.4,z-.25,z).apply_transform(tilt)
    for s in (-1,1):
        yield 'pontoon',block(2*s-.65,2*s+.65,-drop-1.6,-drop-.5,-23,-14.5)
        yield 'abutment',block(1.8*s-.25,1.8*s+.25,-8,-.5,-.5,.75)
    for i in range(26):
        z = -23+i*.25
        yield 'board',block(-3,3,-drop-.5,-drop+.4,z,z+.25)


def tower(levels):
    for x in (-4,0,4):
        for z in (-4,4):
            yield 'pile',rod((x,-8,z),(x,-.56,z),.36)
    for z in (-4,4):
        yield 'sill',block(-5,5,-.56,-.24,z-.3,z+.3)
    for i in range(40):
        yield 'board',block(-5,5,-.24,0,-5+i/4,-4.75+i/4)
    for floor in range(levels):
        y = floor*4
        top = floor==levels-1
        for z in (-4,-2,0,2,4):
            yield from wedged_bent(4,z,y,y+3.6)
            for s in (-1,1):
                if top:
                    yield from tokyo(s*4,y+3.6,z,1 if z>=0 else -1)
        for s in (-1,1):
            if not top:
                yield 'keta',block(s*4-.21,s*4+.21,y+3.6,y+3.84,-5,5)
            for i in range(33):
                x = i/4-4
                if floor or abs(x)>2:
                    yield 'renji',block(x-.045,x+.045,y,y+2.77,s*4-.06,s*4+.06)
            yield 'rail',block(-4,4,y+2.7,y+2.8,s*4-.1,s*4+.1)
        if not top:
            for s in (-1,1):
                yield 'trimmer',block(s*1.65-.15,s*1.65+.15,y+3.6,y+3.84,-4.5,4.5)
                for z in (-4.4,-2.55,2.55,4.4):
                    a,b = sorted((1.8*s,3.79*s))
                    yield 'joist',block(a,b,y+3.6,y+3.84,z-.12,z+.12)
            for z in (-4.4,-2.55,2.55,4.4):
                yield 'header',block(-1.5,1.5,y+3.6,y+3.84,z-.12,z+.12)
            yield from stair(y,(-1)**floor)
            for i in range(40):
                z = (i-20)*.24
                for a,b in ([(-5,-1.5),(1.5,5)] if 10<=i<30 else [(-5,5)]):
                    yield 'board',block(a,b,y+3.84,y+4,z,z+.24)
            yield from sori(6,6,1.8,1,y+3.14,5)
        else:
            for s in (-1,1):
                yield 'keta',block(s*4-.21,s*4+.21,y+4.24,y+4.35,-4,4)
                yield 'header',block(-3.79,3.79,y+4.24,y+4.35,4*s-.08,4*s+.08)
            yield from sori(7,7,6.7,4,y+3.1,16)
            yield 'ridge',block(-.35,.35,y+7,y+7.6,-.35,.35)
            yield 'gold',rod((0,y+7.6,0),(0,y+9,0),.14)
    for i in range(5):
        yield 'threshold',block(-1.5,1.5,-.24,.08*i,-5.25-i*.25,-5-i*.25)


def members(drop=3):
    for i in range(9):
        turn = rotation_matrix(i*tau/9,[0,1,0])
        for role,m in tower(3+(i%3==0)):
            yield role,m.apply_translation([0,0,-27]).apply_transform(turn)
        for role,m in gangway(drop):
            yield role,m.apply_translation([0,-.08,-33.5]).apply_transform(turn)
        # Chord walk between successive towers.
        mid = rotation_matrix((i+.5)*tau/9,[0,1,0])
        z = -27*cos(tau/18)
        for j in range(-24,24):
            yield 'board',block(j/4,(j+1)/4,-.24,0,z-1.7,z+1.7).apply_transform(mid)
        for s in (-1,1):
            c = z+s*1.5
            yield 'beam',block(-6,6,-.65,-.24,c-.16,c+.16).apply_transform(mid)
            yield 'rail',block(-5,5,1,1.16,c-.1,c+.1).apply_transform(mid)
            for j in range(-5,6):
                yield 'baluster',block(j-.07,j+.07,0,1,c-.07,c+.07).apply_transform(mid)
