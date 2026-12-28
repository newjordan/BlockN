"""Imagined Lake Suwa winter court. Ten radial launch halls, metres Y up."""
from math import pi
from trimesh.transformations import rotation_matrix
from .garan import place
from .gojunoto import members as pagoda
from .kigumi import block, wedged_bent
from .woolhall import cut_stock, brace
from .yoshino import roof


def runner():
    """Blind sliding dovetail with two lateral oak stops. Withdraw toward -Z."""
    xs = [-.32,-.1,.1,.32]
    ys = [0,.18,.3,.4,.52,.76]
    zs = [-3,-2.05,-1.95,1.95,2.05,2.8,3]
    for role in ('sole','keel'):
        def keep(i,j,k):
            if j==2 and k in (1,3):
                return False
            return (j==0 or (i==1 and j<4 and k<5)) == (role=='sole')
        m = cut_stock(xs,ys,zs,keep)
        for v in m.vertices:
            if abs(v[0])==.1 and .18<v[1]<=.52:
                v[0] *= 1+(.75/.34)*(v[1]-.18)
        yield role,m
    for z in (-2,2):
        yield 'stop',block(-.44,.44,.3,.4,z-.05,z+.05)


def float_sled():
    for x in (-1.4,1.4):
        yield from place(runner(),x,0)
    for z in range(-2,3):
        yield 'axle',block(-2.4,2.4,.76,1,z-.14,z+.14)
    for j in range(24):
        yield 'board',block(-2.4+j/5,-2.4+(j+1)/5,1,1.16,-3,3)
    for z in (-2,2):
        yield from wedged_bent(1.9,z,1.16,4.8)
        for x in (-1.9,1.9):
            yield 'king',block(x-.12,x+.12,4.8,5.08,z-.13,z+.13)
            for j in range(5):
                y = 1.3+j*.54
                yield 'lamp' if j%2 else 'silk',block(x-.25,x+.25,y,y+.46,z-.76,z-.26)
                yield 'hook',block(x-.06,x+.06,y+.18,y+.28,z-.26,z-.2)
    for x in (-1.9,1.9):
        yield 'plate',block(x-.14,x+.14,5.08,5.28,-3,3)
    for j in range(24):
        x = -2.7+.225*j
        yield 'gold' if j%2 else 'red',block(x,x+.225,5.28,5.44,-3,3)


def hall():
    for z in range(-10,11,4):
        yield from wedged_bent(5,z,.42,8)
        yield 'king',block(-.16,.16,7.61,10.4,z-.16,z+.16)
        for s in (-1,1):
            x = 5*s
            yield 'ishi',block(x-.52,x+.52,0,.42,z-.52,z+.52)
            yield 'brace',brace(x,5.35,z,-2*s,2)
            if z<10:
                for h in (1,6.4):
                    yield 'rail',block(x-.09,x+.09,h,h+.16,z+.2,z+3.8)
                for i in range(14):
                    a = z+.31+i*.25
                    yield 'renji',block(x-.05,x+.05,1.16,6.4,a,a+.07)
    for x in (-5,0,5):
        h = 8 if x else 10.4
        yield 'plate',block(x-.18,x+.18,h,h+(.2225 if x else .32),-12,12)
    yield from place(roof(6,24,7.66,0),0,-12)
    for z in (-8,0,8):
        yield from place(float_sled(),0,z)


def members():
    yield 'ice',block(-54,54,-1,0,-54,54)
    yield from pagoda()
    stock = list(hall())
    for i in range(10):
        turn = rotation_matrix(i*pi/5,[0,1,0])
        for role,m in stock:
            yield role,m.copy().apply_translation([0,0,-37]).apply_transform(turn)
