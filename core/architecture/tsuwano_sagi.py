"""Tsuwano Sagi — imaginary canal shrine for the heron dance. Metres, Y up."""
from math import sin, pi
import trimesh
from .awa_fusuma import pavilion
from .bonsho import rod
from .garan import place
from .woolhall import block, cut_stock

STATIONS = range(-40,41,10)
PIVOTS = [(s*1.3,8,z) for z in STATIONS for s in (-1,1)]


def yoke():
    """Two cheeks through-pegged to the same spindle. Remove pegs along X."""
    xs = [-.52,-.16,.16,.52]
    ys = [-1.5,-.16,-.06,.06,.16,.53]
    zs = [-.96,-.76,-.62,-.48,-.34,.34,.48,.62,.76,.96]
    for k in (1,5):
        yield 'cheek',cut_stock(xs,ys,zs[k:k+4],lambda i,j,k:
                                j in (0,4) or i!=1 and (j!=2 or k!=1))
    yield 'shaft',cut_stock(xs[1:3],ys[1:5],zs,lambda i,j,k:j!=1 or k not in (2,6))
    for z in (-.55,.55):
        yield 'peg',block(-.72,.72,-.06,.06,z-.07,z+.07)


def wing():
    yield 'eye',trimesh.creation.annulus(.234,.44,height=.54,sections=48)
    yield 'spar',block(.43,8.6,-.12,.12,-.15,.15)
    for j in range(32):
        x = .6+j*.25
        drop = .55+2.45*sin(pi*j/32)**.7
        for r,a,b in [('silk',0,.8),('mist',.8,.94),('ink',.94,1)]:
            m = block(x,x+.247,-.12-b*drop,-.12-a*drop,-.06,.06)
            m.vertices[:,0] -= .32*(m.vertices[:,1]+.12)
            yield r,m


def flock():
    for x,y,z in PIVOTS:
        for r,m in yoke():
            yield r,m.apply_translation([x,y,z])
        yield from place(((r,m.apply_translation([0,y,0])) for r,m in wing()),x,z,2 if x<0 else 0)


def bridge(z):
    for x in range(-12,13,4):
        for d in (-1.6,1.6):
            yield 'red',block(x-.25,x+.25,-1,2.15,z+d-.25,z+d+.25)
            if x<12:
                yield 'brace',rod((x,.1,z+d),(x+4,2,z+d),.14)
        yield 'beam',block(x-.3,x+.3,2.15,2.5,z-2.4,z+2.4)
    for j in range(12):
        a = z-2.4+j*.4
        yield 'board',block(-13,13,2.5,2.8,a,a+.4)
    yield 'stem',block(-.65,.65,2.8,5.9,z-.65,z+.65)
    yield 'sill',block(-2,2,5.9,6.5,z-.84,z+.84)
    yield 'silk',rod((0,6.5,z),(0,9,z),.72)
    yield 'silk',rod((0,9,z),(0,11,z-.84),.32)
    yield 'silk',rod((0,11,z-.74),(0,11,z-1.85),.5)
    yield 'gold',rod((0,11,z-1.85),(0,10.6,z-3.5),.16)
    for s in (-1,1):
        yield 'ink',rod((s*.46,11.12,z-1.52),(s*.52,11.12,z-1.52),.092)


def members():
    yield 'water',block(-13,13,-1,0,-53,48)
    for z in STATIONS:
        yield from bridge(z)
    for s in (-1,1):
        x = 20*s
        yield 'bank',block(x-7,x+7,-1,2.8,-48,48)
        for z in (-32,0,32):
            for r,m in place(pavilion(15,6,9,6,22),x,z,1):
                yield r,m.apply_translation([0,2.8,0])
            for i in range(75):
                a = z-15+.4*i
                yield 'board',block(x-6,x+6,2.8,3,a,a+.4)
            for j in range(4):
                a = x+s*(-1.5+1.4*j)
                h = 3.35+j*.36
                yield 'bench',block(a-.6,a+.6,3,h,z-14,z+14)
                for i in range(28):
                    b = z-14+i
                    yield 'mat',block(a-.5,a+.5,h,h+.08,b,b+.98)
            for i in range(-14,15,2):
                a = x-4*s
                yield 'cord',rod((a,9,z+i),(a,11.6,z+i),.045)
                yield 'lamp',rod((a,8,z+i),(a,9,z+i),.44)
    yield 'bank',block(-29,29,-1,2.8,48,76)
    for upper in (False,True):
        args = (19,7,22,10,30,True) if upper else (27,13,15,6,42)
        for r,m in pavilion(*args):
            yield r,m.apply_translation([0,2.8,62])
    for i in range(101):
        x = -20+.4*i
        yield 'red' if i%5==0 else 'paper',block(x-.18,x+.18,2.8,16,64,64.3)
    yield from flock()
