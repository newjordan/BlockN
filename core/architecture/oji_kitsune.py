"""Ōji foxfire avenue. Imagined New Year lantern procession; metres, Y up."""
from math import sin, cos
import numpy as np
import trimesh
from .kigumi import block, wedged_bent, tokyo
from .nagahama import roof, SIGNS
from .woolhall import cut_stock


def bored(half, depth, eyes):
    """Octagonal sockets for round kashi pins, cut through the whole board."""
    grid = [-half, *(x+d for x in eyes for d in (-.1,0,.1)), half]
    m = cut_stock(grid,[-.2,-.1,0,.1,.2],[-depth,depth],
                  lambda i,j,k: i%3==0 or j in (0,3))
    x,y,z = m.vertices.T
    for c in eyes:
        mask = (abs(x-c)<.101)&(abs(y)<.101)
        x[mask],y[mask] = (np.array([x[mask]-c,y[mask]])*.1/np.hypot(x[mask]-c,y[mask]))+np.array([[c],[0]])
    return m


def lift(angle):
    """Three X pairs on staggered planes. Symmetric travel imposed externally."""
    if not .43 <= angle <= 1.18:
        raise ValueError('outside crosshead travel')
    a,h = 2.5*cos(angle),5*sin(angle)
    blade = bored(2.74,.085,[-2.5,0,2.5])
    for j in range(3):
        for s in SIGNS:
            rot = trimesh.transformations.rotation_matrix(s*angle,[0,0,1])
            yield 'link',blade.copy().apply_transform(rot).apply_translation([0,(j+.5)*h,s*(.1+.19*(j%2))])
        yield 'pivot',trimesh.creation.cylinder(.09,.8,sections=24).apply_translation([0,(j+.5)*h,0])
    for j in range(4):
        for s in SIGNS:
            yield 'axle',trimesh.creation.cylinder(.09,1.62,sections=24).apply_translation([s*a,j*h,0])
        if j in (0,3):
            for t in SIGNS:
                rail = cut_stock([-3,-2.6,-.5,.5,2.6,3],[-.42,-.2,.2,.42],[-.15,.15],
                                 lambda i,k,l: k!=1 or i not in (1,3))
                yield 'hinoki',rail.apply_translation([0,j*h,t*.6])
                for s in SIGNS:
                    yield 'shoe',bored(.27,.15,[0]).apply_translation([s*a,j*h,t*.6])


def lantern(x,y,z,r):
    for j in range(3):
        level = y+j*r
        yield 'lacquer',block(x-r,x+r,level,level+.13*r,z-r,z+r)
        if j<2:
            yield 'paper',block(x-.86*r,x+.86*r,level+.13*r,level+r,z-.86*r,z+.86*r)


def stand(height):
    for z in range(-6,7,3):
        yield from wedged_bent(5,z,0,4.1)
        yield 'sill',block(-6,6,4.1,4.7,z-.29,z+.29)
        yield from wedged_bent(5,z,5,height)
        for s in SIGNS:
            yield 'ishi',block(5*s-.5,5*s+.5,-.5,0,z-.5,z+.5)
            yield from tokyo(5*s,height,z,1 if z>=0 else -1)
    for i in range(48):
        yield 'board',block(i/4-6,i/4-5.75,4.7,5,-8,8)
    for s in SIGNS:
        yield 'keta',block(5*s-.2,5*s+.2,height+.64,height+.97,-7.4,7.4)
        for i in range(15):
            yield from lantern(5.8*s,height-1.3,i-7,.43)
            yield 'hanger',block(5.8*s-.04,5.8*s+.04,height-1.3+2.13*.43,height+.64,i-7.04,i-6.96)
        yield 'eave',block(5.8*s-.11,5.8*s+.11,height+.64,height+.83,-7.3,7.3)
        for z in (-6,0,6):
            yield 'arm',block(min(5*s,5.8*s)-.1,max(5*s,5.8*s)+.1,height+.83,height+.95,z-.08,z+.08)
        for i in range(12):
            for j in range(3):
                x = (1.55+j)*s
                yield 'mat',block(x-.48,x+.48,5,5.08,i-6,i-5.04)
        for i in range(29):
            if abs(i-14)<6:
                continue
            yield 'renji',block(5.8*s-.07,5.8*s+.07,5,6.1,i/2-7.06,i/2-6.94)
        for lo,hi in ((-7.2,-3),(3,7.2)):
            yield 'lacquer',block(5.8*s-.12,5.8*s+.12,6.1,6.3,lo,hi)
    for z in (-6,0,6):
        yield 'tie',block(-5.2,5.2,height+.97,height+1.28,z-.22,z+.22)
        yield 'king',block(-.2,.2,height+1.28,height+5.67,z-.2,z+.2)
    yield from roof(7.2,7.9,height+.67,5,24,48)


def gallery(n):
    angle = .46+.17*(4-abs(n))
    for s in SIGNS:
        for role,m in stand(11+1.15*(4-abs(n))):
            yield role,m.apply_translation([12*s,0,0])
    for z in (-2,2):
        yield from wedged_bent(5,z,0,4)
        yield 'beam',block(-6,6,4,4.7,z-.3,z+.3)
        for s in SIGNS:
            yield 'ishi',block(5*s-.5,5*s+.5,-.5,0,z-.5,z+.5)
    for i in range(48):
        yield 'bridge',block(i/4-6,i/4-5.75,4.7,5,-2.6,2.6)
    for role,m in lift(angle):
        yield role,m.apply_translation([0,5.42,0])
    y = 5.84+15*sin(angle)
    yield 'lacquer',block(-3.5,3.5,y,y+.18,-1,1)
    for i in range(-2,3):
        yield from lantern(i*1.36,y+.18,0,.66)
    # Paired triangular fox ears over the central light.
    for s in SIGNS:
        m = block(-.32,.32,0,.88,-.54,.54)
        x,v,z = m.vertices.T
        x *= 1-v
        x += s*(.33+.26*v)
        yield 'ear',m.apply_translation([0,y+.18+2.13*.66,0])


def members():
    yield 'path',block(-20,20,-.8,-.5,-74,74)
    for n in range(-4,5):
        for role,m in gallery(n):
            yield role,m.apply_translation([0,0,16*n])
