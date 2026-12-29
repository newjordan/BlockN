"""Motława rope quay. Imagined Baltic lift arcade, metres Y up.
Constant effective winding radius; no rope layering or load simulation.
"""
from math import pi, tan
import numpy as np
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .kigumi import block
from .woolhall import brace, cut_stock

LIFTS = (-36,-12,12,36)


def cradle(d=.08):
    """Two horns pass through the lid. Opposite draw along X."""
    z = [-1.2,-.98,-.93,-.73,-.68,-.46,.46,.68,.73,.93,.98,1.2]
    y = [-1,-.46,0,.46,.6,.81,1]
    for role,base in [('heel',True),('lid',False)]:
        def keep(i,j,k):
            if k==5 and j in (1,2) or k in (2,8) and j==4:
                return False
            return (j<2 or i==1 and k in (1,2,3,7,8,9))==base
        m = cut_stock([-.5,-.32,.32,.5],y,z,keep)
        x,h,b = m.vertices.T
        h[h==.81] += (x*np.sign(b)*d)[h==.81]
        yield role,m
    for s in (-1,1):
        m = block(-.78,.78,.6,.81,s*.83-.1,s*.83+.1)
        x,h,_ = m.vertices.T
        h[h>.7] += s*d*x[h>.7]
        yield 'draw',m


def engine():
    yield 'axle',rod((-6.6,0,0),(6.6,0,0),.45)
    yield 'barrel',rod((-1.7,0,0),(1.7,0,0),.96)
    for x in (-3.7,3.7):
        for i in range(72):
            t = rotation_matrix(i*pi/36,[1,0,0])
            def sector(a,b,r,R):
                m = block(a,b,r,R,-1,1)
                m.vertices[:,2] *= m.vertices[:,1]*tan(pi/72)
                return m.apply_transform(t)
            yield 'tread' if i%2 else 'board',sector(x-1,x+1,4.2,4.38)
            for a in (x-1,x+.8):
                yield 'rim',sector(a,a+.2,3.85,4.2)
                if not i%6:
                    yield 'spoke',block(a,a+.2,.44,3.85,-.104,.104).apply_transform(t)
    yield 'rope',rod((0,-12,1),(0,0,1),.04)
    yield 'hook',rod((0,-12.6,1),(0,-12,1),.14)
    for j in range(6):
        for i in range(12):
            a,b = -1.5+.25*i,-14.1+.25*j
            yield 'crate' if (i+j)%3 else 'board',block(a,a+.25,b,b+.25,0,2)
    for a in (-1.1,.9):
        for b in (0,2):
            yield 'rim',block(a,a+.2,-14.1,-12.6,b-.04,b+.04)


def moving():
    for x in LIFTS:
        for r,m in engine():
            yield r,m.apply_translation((x,15,0))


def hall(tower,height):
    depth = 6 if tower else 14
    for s in (-1,1):
        for z in range(-depth,depth+1,4):
            yield 'oak',block(s*5.78-.22,s*5.78+.22,0,height,z-.21,z+.21)
            if z==depth:
                continue
            for h in range(0,height,4):
                yield 'tie',block(s*5.78-.22,s*5.78+.22,h,h+.26,z,z+4)
                if not tower or h<8 or h>=20:
                    for i in range(10):
                        a = z+.4*i
                        yield 'plaster' if not tower else 'red',block(s*5.7-.08,s*5.7+.08,h+.26,h+4,a,a+.4)
        if tower:
            yield 'tie',block(s*6-.5,s*6+.5,13.3,14,-6,6)
            for r,m in cradle():
                yield r,m.apply_translation((s*6,15,0))
        for h in range(0,height,4):
            if tower and h<20:
                continue
            yield 'tie',block(-6,6,h,h+.3,s*depth-.2,s*depth+.2)
            for x in (-6,-2,2):
                yield 'oak',block(x-.14,x+.14,h,h+4,s*depth-.2,s*depth+.2)
                yield 'plaster',block(x,x+4,h+.3,h+4,s*depth-.08,s*depth+.08)
                yield 'tie',brace(x,h+.3,s*(depth+.16),4,3.7)
                yield 'glass',block(x+1.25,x+2.75,h+1,h+3,s*(depth+.3)-.05,s*(depth+.3)+.05)
                for a in (1.25,2,2.75):
                    yield 'gold',block(x+a-.05,x+a+.05,h+1,h+3,s*(depth+.36)-.04,s*(depth+.36)+.04)
        for i in range(7):
            w = 6.3-.9*i
            yield 'red',block(-w,w,height+1.2*i,height+1.2*i+1.2,s*depth-.24,s*depth+.24)
            yield 'gold',block(-w,w,height+1.2*i+1.08,height+1.2*i+1.2,s*depth-.31,s*depth+.31)
        for i in range(20):
            for j in range(4*depth):
                a = -depth+.5*j
                m = block(i*.33,(i+1)*.33,height,height+.16,a,a+.5)
                m.vertices[:,1] += 7.2-1.2*m.vertices[:,0]
                yield ('slate' if tower else ('clay','red','clay')[(i+j)%3]),m.apply_transform(rotation_matrix((s+1)*pi/2,[0,1,0]))
    if tower:
        for z in (-6,6):
            for h in (8,20):
                yield 'tie',block(-6,6,h,h+.45,z-.23,z+.23)
                for s in (-1,1):
                    yield 'oak',brace(s*5.7,h-4,z,-s*3,4)


def members():
    yield 'water',block(-59,59,-2,-1,-20,27)
    for i in range(216):
        a = i*.5-54
        yield 'board',block(a,a+.5,-.45,0,-16,16)
    for i in range(-4,5):
        tower = bool(i%2)
        for r,m in hall(tower,24 if tower else 12+4*(2-abs(i)//2)):
            yield r,m.apply_translation((12*i,0,0))
    yield from moving()
