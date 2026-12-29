"""Cham crossing: speculative Bhutanese cypress bazam with ballast galleries. Y up."""
from itertools import product
from math import pi
from trimesh.transformations import rotation_matrix
from .dzong import tower
from .woolhall import block, cut_stock, brace

LANES = tuple(1.4*i for i in range(-4,5))
HEELS = (35,43)


def lift(n, neck=.1):
    """Butterfly keys pass through both tiers; flare the socket and key together."""
    if not 0 <= n < 8 or not .06 <= neck <= .16:
        raise ValueError('course or waist outside stock')
    tip = 30-2.8*n
    def flare(m,c):
        x,_,z = m.vertices.T
        mask = abs(abs(x-c)-neck)<1e-8
        x[mask] += (x[mask]-c)*abs(z[mask]-1.4*(z[mask]/1.4).round())*.45/neck
        return m
    for z in LANES:
        xs = [tip,*[c+d for c in HEELS for d in (-neck,neck)],47]
        m = cut_stock(xs,[0,.8],[z-.4,z-.22,z,z+.22,z+.4],
                      lambda i,j,k: not (i%2 and k in (1,2)))
        for c in HEELS:
            flare(m,c)
        yield 'cypress',m
    for c in HEELS:
        zs = [-6.4,*[z+d for z in LANES for d in (-.22,0,.22)],6.4]
        m = cut_stock([c-.5,c-neck,c+neck,c+.5],[.8,1.2],zs,
                      lambda i,j,k: i!=1 or k%3==0)
        yield 'deadman',flare(m,c)
        for z in LANES:
            key = cut_stock([c-neck,c+neck],[0,.8,1.2],[z-.22,z,z+.22],lambda *p: True)
            yield 'butterfly',flare(key,c)
    for i in range(n+1):
        x = tip+1+2.8*i
        yield 'bolster',block(x-.48,x+.48,.8,1.2,-6.4,6.4)
    for z in LANES[:-1]:
        yield 'ballast',block(32,47,0,.8,z+.4,z+1)
    for a,b in ((32,34.5),(35.5,42.5),(43.5,47)):
        yield 'ballast',block(a,b,.8,1.2,-6.4,6.4)


def bank():
    yield 'ishi',block(32,55,-19,-9.6,-15,15)
    for n in range(8):
        for role,m in lift(n):
            yield role,m.apply_translation([0,1.2*(n-8),0])
    yield 'ishi',block(47,55,-9.6,1,-6.4,6.4)
    for s in (-1,1):
        yield 'sangi',block(32,55,-9.6,1,*sorted((6.4*s,15*s)))
        yield 'plaster',block(33,53,1,10,*sorted((6.5*s,12*s)))
        for x in range(34,54,2):
            yield 'pillar',block(x-.28,x+.28,1,9,6*s-.28,6*s+.28)
            for j in range(4):
                w = .35+.2*j
                yield ('gold','vermilion')[j%2],block(x-w,x+w,9+j/4,9.25+j/4,6*s-w,6*s+w)
    for role,m in tower(10,12,4):
        yield role,m.apply_translation([43,12,0])
    for z in LANES:
        yield 'stringer',block(9,47,0,.8,z-.36,z+.36)


def gallery():
    for z in LANES:
        yield 'drop',block(-9,9,0,.8,z-.36,z+.36)
    for i in range(470):
        x = i/5-47
        yield 'board',block(x,x+.2,.8,1,-6.4,6.4)
    for x in range(-32,33,4):
        yield 'tie',block(x-.22,x+.22,6,6.4,-7,7)
        yield 'king',block(x-.18,x+.18,6.4,9.3,-.18,.18)
        for s in (-1,1):
            z = 5.6*s
            yield 'pillar',block(x-.2,x+.2,1,5.6,z-.2,z+.2)
            for d in (-1,1):
                if abs(x+d)<=32:
                    yield 'knee',brace(x,4,z,d*1.6,1.6)
            m = block(x-.16,x+.16,9.3,9.6,*sorted((0,s*7.2)))
            m.vertices[:,1] -= .4*abs(m.vertices[:,2])
            yield 'rafter',m
    for s in (-1,1):
        z = s*5.6
        yield 'vermilion',block(-32.2,32.2,5.6,6,z-.21,z+.21)
        for x in range(-32,32,4):
            yield 'rail',block(x+.2,x+3.8,2.3,2.5,z-.12,z+.12)
            for i in range(15):
                u = x+.32+i*.24
                yield 'jade',block(u-.06,u+.06,1,2.3,z-.07,z+.07)
                yield ('gold','flag','vermilion','jade','plaster')[i%5],block(u-.11,u+.11,4.65+.05*abs(i-7),5.6,z-.29,z-.25)
        for i,j in product(range(260),range(24)):
            x = i/4-32.5
            m = block(x,x+.25,9.6,9.74,*sorted((s*j*.3,s*(j+1)*.3)))
            m.vertices[:,1] -= .4*abs(m.vertices[:,2])
            yield ('gold' if j in (0,22) else 'kawara'),m


def members():
    yield 'river',block(-32,32,-20,-17,-36,36)
    for a in (0,pi):
        for role,m in bank():
            yield role,m.apply_transform(rotation_matrix(a,[0,1,0]))
    yield from gallery()
