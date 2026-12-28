"""Foumban-inspired audience court. Invented polygonal bamboo crowns, metres Y up."""
from math import pi, tan
import numpy as np
from .garan import place
from .hida import timber
from .kenroku import point, sector
from .kigumi import block
from .woolhall import cut_stock


BAY = pi/8
R = 5.5


def saddle():
    """Two mitred laminated hoops share a V-bottomed radial birdsmouth insert."""
    for z in (-.4,.4):
        m = cut_stock([-1,-.24,0,.24,1],[0,.26,.54],[z-.16,z+.16],
                      lambda i,j,k: not j or i in (0,3))
        x,y,d = m.vertices.T
        ends = abs(x)==1
        x[ends] *= (R+d[ends])*tan(BAY/2)
        y[(x==0)&(y>0)] = .12
        yield 'hoop',m
    # Bored from above; square drift continues through the stool between rails.
    m = cut_stock([-.24,-.08,0,.08,.24],[.26,.8],[-1,-.08,.08,1],
                  lambda i,j,k: k!=1 or i in (0,3))
    x,y,_ = m.vertices.T
    low = y<.8
    y[low] = .12+.14*abs(x[low])/.24
    yield 'saddle',m
    yield 'stool',cut_stock([-.48,-.08,.08,.48],[-.46,0],[-.7,-.08,.08,.7],
                            lambda i,j,k: i!=1 or k!=1)
    yield 'drift',block(-.08,.08,-.46,.94,-.08,.08)


def crown(a):
    for role,m in saddle():
        m.apply_translation([0,27,R])
        yield role,m.apply_transform(rotation(a))


def rotation(a):
    from trimesh.transformations import rotation_matrix
    return rotation_matrix(a,[0,1,0])


def hall():
    yield 'dais',block(-16,16,-.5,0,-16,16)
    yield 'king',block(-.52,.52,0,39,-.52,.52)
    for i in range(16):
        a = i*BAY
        yield from crown(a)
        yield 'pillar',timber(point(a,0,R),point(a,26.54,R),.36)
        for h in (4,12,20,25):
            yield 'tie',timber(point(a,h,R),point(a+BAY,h,R),.19)
            for s in (-1,1):
                yield 'brace',timber(point(a,h-1.5,R),point(a+s*BAY/2,h,R-.1),.11)
        # Rafter underside bears on the outer edge of the radial saddle.
        beam = block(-.18,.18,37.55,37.95,.5,19)
        beam.vertices[:,1] -= 1.5*beam.vertices[:,2]
        yield 'principal',beam.apply_transform(rotation(a))
        for q in range(3):
            t = a+q*BAY/3
            b = t+BAY/3
            yield 'pillar',timber(point(t,0,15),point(t,14,15),.28)
            yield 'lintel',sector(t,b,14,14.65,15.35,.525)
            yield 'knee',timber(point(t,8,15),point(t,10.55,18),.16)
            if i*3+q not in (0,23,24,47):
                yield 'screen',sector(t,b,0,13,13.14,12)
                for j in range(6):
                    u = t+j*BAY/18
                    yield 'reed',timber(point(u,0,13.2),point(u,12,13.2),.055)
                for j in range(5):
                    h = 1+2.25*j
                    for side in (-1,1):
                        edge = t if side<0 else b
                        for dy in (-1,1):
                            yield 'ivory' if j%2 else 'red',timber(
                                point(edge,h,13.4),point((t+b)/2,h+dy,13.4),.09)
            for j in range(27):
                r = .5+j*18.5/27
                s = .5+(j+1)*18.5/27
                role = 'black' if j in (5,16,25) else ('straw' if (i+j+q)%3 else 'rush')
                yield role,sector(t,b,37.95-1.5*r,r,s,.44,-1.5*(s-r))
            yield 'gold',sector(t,b,37,.45,.96,.66)
    for j in range(6):
        yield 'tread',block(-2.2,2.2,-.5,-.08*j,-16.4-.4*j,-16-.4*j)


def members():
    yield 'earth',block(-59,59,-1,-.5,-58,48)
    for x,z,scale in [(0,17,1.25),(-36,24,.64),(36,24,.64),(-38,-6,.73),
                      (38,-6,.73),(-24,-36,.82),(24,-36,.82)]:
        for role,m in place(hall(),x,z,scale=scale):
            yield role,m.apply_translation([0,.5*(scale-1),0])
