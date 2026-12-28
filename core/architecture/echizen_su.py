"""Imagined Echizen river palace for the first paper of the year. Metres, Y up.
The sugeta rocks about two collinear wooden edges; ideal line contact, not dynamics.
"""
from math import pi
import numpy as np
import trimesh
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock


def fulcrum():
    """V bed on a blind tenon. A removable transverse pin crosses all three webs."""
    xs = [-.75,-.5,-.2,0,.2,.5,.75]
    ys = [-.95,-.8,-.68,-.55,.3]
    zs = [-.32,-.07,.07,.32]
    m = cut_stock(xs,ys,zs,lambda i,j,k: not (2<=i<=3 and j<3 or j==k==1))
    x,y,_ = m.vertices.T
    y[y==.3] = np.minimum(.3,.6*abs(x[y==.3]))
    yield 'bed',m
    yield 'stile',cut_stock([-.5,-.2,.2,.5],[-2,*ys[:-1]],zs,
                            lambda i,j,k: j==0 or i==1 and not (j==2 and k==1))
    yield 'pin',block(-.9,.9,-.8,-.68,-.07,.07)
    yield 'knife',trimesh.convex.convex_hull([(x,y,z) for z in (-.32,.32)
                                          for x,y in ((0,0),(-.24,.62),(.24,.62))])


def cradle(angle):
    if abs(angle)>pi/8:
        raise ValueError('screen travel')
    rot = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    for s in (-1,1):
        z = 2.5*s
        for role,m in fulcrum():
            if role=='knife':
                m.apply_transform(rot)
            yield role,m.apply_translation([0,0,z])
        yield 'handle',block(-3,3,.62,.86,z-.32,z+.32).apply_transform(rot)
        yield 'rim',block(2.4*s-.1,2.4*s+.1,.62,.86,-2.18,2.18).apply_transform(rot)
        yield 'vat',block(-3,3,-2,-.65,2*s-.12,2*s+.12)
        yield 'vat',block(2.88*s-.12,2.88*s+.12,-2,-.65,-1.88,1.88)
    yield 'pulp',block(-2.76,2.76,-2,-.8,-1.88,1.88)
    for i in range(92):
        x = i*.05-2.3
        yield 'bamboo',block(x,x+.046,.72,.75,-2.18,2.18).apply_transform(rot)
    for i in range(-8,9):
        z = i*.25
        yield 'thread',block(-2.3,2.3,.75,.764,z-.015,z+.015).apply_transform(rot)


def hall(level):
    for s in (-1,1):
        for role,m in cradle(s*(level+1)*pi/24):
            yield role,m.apply_translation([4*s,3,0])
    for i in range(2+level):
        a,b,h = 10-2*i,8-i,10+6*i
        last = i==1+level
        for z in (-b,0,b):
            yield from wedged_bent(a,z,1 if not i else h-5.2,h)
            if not last:
                yield 'transfer',block(-a-.2,a+.2,h,h+.4,z-.25,z+.25)
        for s in (-1,1):
            if not last:
                yield 'plate',block(s*(a-2)-.25,s*(a-2)+.25,h+.4,h+.8,-b,b)
            for x in (-a,-a/2,0,a/2,a):
                if abs(x)!=a:
                    yield 'pillar',block(x-.24,x+.24,1 if not i else h-5.2,h-.65,s*b-.24,s*b+.24)
                yield from mitesaki(x,h,s*b,s)
            yield 'girt',block(-a-1,a+1,h+1.8,h+2,s*(b+1.8)-.2,s*(b+1.8)+.2)
            if i:
                yield 'plaster',block(-a,a,h-2.4,h-1.5,s*b-.1,s*b+.1)
                for k in range(-4*a,4*a):
                    yield 'renji',block(k/4,k/4+.09,h-1.5,h-.65,s*b-.08,s*b+.08)
                yield 'plaster',block(s*a-.1,s*a+.1,h-2.4,h-.65,-b,b)
            else:
                for k in range(-9,10,2):
                    yield 'washi',block(k-.88,k+.88,5.2,8.9,s*7.5-.04,s*7.5+.04)
                    yield 'seal',block(k-.25,k+.25,5.7,6.2,s*7.5-.05,s*7.5+.05)
                yield 'rod',block(-10,10,8.9,9.35,s*7.5-.1,s*7.5+.1)
        if last:
            yield 'king',block(-.18,.18,h-.39,h+8,-.18,.18)
        else:
            for x in (-a/2+1,0,a/2-1):
                for s in (-1,1):
                    yield 'sleeper',block(x-.25,x+.25,h+.4,h+.8,s*(b-.525)-.775,s*(b-.525)+.775)
        yield from sori(a+3,b+3,b+2.8 if last else 3.8,6 if last else 2.3,h+2,rows=10)
    yield 'ridge',block(b-a-.6,a-b+.6,h+8,h+8.6,-.2,.2)


def members():
    yield 'river',block(-7,7,-1,.1,-54,54)
    for s in (-1,1):
        yield 'ishi',block(19*s-12,19*s+12,-1,.7,-54,54)
        for j in range(-216,216):
            yield 'board',block(19*s-12,19*s+12,.7,1,j/4,j/4+.25)
    for z in (-39,-13,13,39):
        for s in (-1,1):
            for role,m in hall(int(abs(z)==13)):
                yield role,m.apply_translation([19*s,0,z])
            yield 'beam',block(-7,7,.18,.7,z+2*s-.2,z+2*s+.2)
            for j in range(-7,8):
                yield 'railpost',block(j-.08,j+.08,1,2.2,z+2*s-.08,z+2*s+.08)
            yield 'rail',block(-7.2,7.2,2.2,2.36,z+2*s-.1,z+2*s+.1)
        for j in range(-28,28):
            yield 'tread',block(j/4,j/4+.25,.7,1,z-2.3,z+2.3)
