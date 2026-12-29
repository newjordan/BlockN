"""First flush at Uji: a speculative stepped river palace. Metres, Y up.
Each chest rolls without slip on two faceted parabolic shoes, not a fixed axle.
"""
from math import atan, hypot
import numpy as np
from trimesh.transformations import rotation_matrix
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock


def shoe():
    """Two elm halves pulled together by a sliding through-butterfly."""
    for side in (-1,1):
        xs = sorted(side*i/10 for i in range(21))
        m = cut_stock(xs,[0,.56,.76,.96,1.15],[-.26,.26],
                      lambda i,j,k: j in (0,3) or abs(xs[i]+xs[i+1])>.4)
        x,y,_ = m.vertices.T
        y[y==0] = x[y==0]**2/10
        # Keep intermediate edge nodes on both mating faces.
        x[(y==.76) & (abs(x)<=.2)] *= .5
        yield 'heel' if side<0 else 'toe',m
    key = cut_stock([-.2,-.1,0,.1,.2],[.56,.76,.96],[-.36,.36],lambda *p: True)
    x,y,_ = key.vertices.T
    x[(y==.76) & (abs(x)<=.2)] *= .5
    yield 'butterfly',key


def roll(angle):
    if not -.32<=angle<=.32:
        raise ValueError('beyond shoe travel')
    # Walk the chord lengths out from the neutral vertex. At a change of
    # pivot the whole intervening facet lies flat so both solutions agree.
    n = sum(atan((2*i+1)/100)<abs(angle) for i in range(20))
    sign = -1 if angle>0 else 1
    x = sign*n/10
    run = sign*sum(hypot(.1,(2*i+1)/1000) for i in range(n))
    t = rotation_matrix(angle,[0,0,1])
    t[:3,3] = [run,0,0]-t[:3,:3]@[x,x*x/10,0]
    return t


def chest(angle):
    t = roll(angle)
    for s in (-1,1):
        z = 1.6*s
        yield 'track',block(-3,3,-.42,0,z-.32,z+.32)
        for role,m in shoe():
            yield role,m.apply_translation([0,0,z]).apply_transform(t)
        for j in range(7):
            y = 1.35+j*.2
            yield 'cedar',block(-2.5,2.5,y,y+.2,1.94*s-.06,1.94*s+.06).apply_transform(t)
            yield 'cedar',block(2.44*s-.06,2.44*s+.06,y,y+.2,-1.88,1.88).apply_transform(t)
        for x in (-2,0,2):
            yield 'band',block(x-.055,x+.055,1.35,2.75,2.03*s-.03,2.03*s+.03).apply_transform(t)
    yield 'sole',block(-2.5,2.5,1.15,1.35,-2,2).apply_transform(t)
    for i in range(34):
        x = (i-17)*.14
        yield 'matcha',block(x,x+.14,1.35,2.32+.025*(7*i%5),-1.88,1.88).apply_transform(t)


def gallery(level):
    for s in (-1,1):
        for role,m in chest(s*(level-1)*.31):
            yield role,m.apply_translation([5*s,.42,0])
    for i in range(level+2):
        a,b,h = 10-i,7-i,8+5*i
        last = i==level+1
        for z in (-b,0,b):
            yield from wedged_bent(a,z,0 if not i else h-4.3,h)
            if not last:
                yield 'transfer',block(-a-.2,a+.2,h,h+.35,z-.22,z+.22)
        for s in (-1,1):
            if not last:
                for x in range(-2,3):
                    c = x*(a-1)/2
                    yield 'sleeper',block(c-.23,c+.23,h+.35,h+.7,s*b-1.24,s*b+1.24)
            for x in (-a,-a/2,0,a/2,a):
                if abs(x)<a:
                    yield 'pillar',block(x-.21,x+.21,0 if not i else h-4.3,h-.65,s*b-.21,s*b+.21)
                yield from mitesaki(x,h,s*b,s)
            yield 'girt',block(-a-1,a+1,h+1.8,h+2,s*(b+1.8)-.2,s*(b+1.8)+.2)
            if i:
                yield 'plaster',block(-a,a,h-2,h-1.45,s*b-.1,s*b+.1)
                yield 'plaster',block(s*a-.1,s*a+.1,h-2,h-.65,-b,b)
                for j in range(-4*a,4*a):
                    yield 'renji',block(j/4,j/4+.08,h-1.45,h-.65,s*b-.08,s*b+.08)
            else:
                yield 'rod',block(-10,10,7,7.35,s*6.6-.09,s*6.6+.09)
                for j in range(-9,10,2):
                    yield 'noren',block(j-.95,j+.95,4.25,7,s*6.6-.035,s*6.6+.035)
                    yield 'crest',block(j-.28,j+.28,4.98,5.54,s*6.6-.05,s*6.6+.05)
        yield from sori(a+3,b+3,b+2.9 if last else 3.6,5 if last else 1.8,h+2,rows=12)
    yield 'king',block(-.2,.2,h-.39,h+7,-.2,.2)
    yield 'ridge',block(-3.5,3.5,h+7,h+7.55,-.22,.22)


def members():
    for level in range(3):
        z,y = 24*(level-1),2+4*level
        yield 'river',block(-5,5,-1,y-1,z-12,z+12)
        if level:
            for j in range(50):
                yield 'foam',block(j/5-5,j/5-4.8,y-5,y-1,z-12.15-.05*(j%4),z-12)
        for s in (-1,1):
            x = 18*s
            yield 'ishi',block(x-13,x+13,-1,y-.3,z-9,z+9)
            for j in range(-36,36):
                yield 'board',block(x-13,x+13,y-.3,y,z+j/4,z+(j+1)/4)
            for role,m in gallery(level):
                yield role,m.apply_translation([x,y,z])
            if level<2:
                for j in range(20):
                    yield 'tread',block(x-4,x+4,-1,y+.2*(j+1),z+9+.3*j,z+9.3+.3*j)
            c = z+2*s
            yield 'beam',block(-5,5,y-.85,y-.3,c-.18,c+.18)
            for j in range(-5,6):
                yield 'railpost',block(j-.08,j+.08,y,y+1.18,c-.08,c+.08)
            yield 'rail',block(-5.1,5.1,y+1.18,y+1.32,c-.1,c+.1)
        for j in range(-20,20):
            yield 'board',block(j/4,(j+1)/4,y-.3,y,z-2.3,z+2.3)
