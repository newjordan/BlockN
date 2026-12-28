"""Nara-inspired seven-storey east and west towers. Metres, Y up.
Forked heart logs alternate their splice elevations across the court.
A transverse head bar suspends the four-sided bronze rain skirt.
"""
from math import pi
import numpy as np
from trimesh.transformations import rotation_matrix
from .gojunoto import front, transfer, sorin
from .kigumi import block, sori, wedged_bent
from .woolhall import cut_stock


def mast(offset):
    levels = [14+offset,30+offset,46+offset]
    xs = [-.6,-.24,.24,.6]
    for n,(a,b) in enumerate(zip([1,*levels],[*levels,62])):
        bottom = [1] if not n else [a-1,a-.14,a+.14,a+1]
        top = [61,62] if n==3 else [b-1,b-.14,b+.14,b+1]
        ys = bottom+top
        zs = [-.6,-.2,.2,.6]
        if n==3:
            ys.insert(-1,61.44)

        def stock(i,j,k):
            if j<len(bottom)-1:
                return i==1 and not (j==1 and k==1)
            t = j-len(bottom)
            if t<0:
                return True
            if n==3:
                return not (t==0 and k==1)
            return i!=1 and not (t==1 and k==1)

        m = cut_stock(xs,ys,zs,stock)
        for h in levels:
            taper(m,h)
        yield 'heart',m
        if n<3:
            key = cut_stock([-.84,*xs,.84],[b-.14,b+.14],[-.2,.2],lambda *_: True)
            taper(key,b)
            yield 'drive',key


def taper(m,h):
    x,y,_ = m.vertices.T
    mask = np.isclose(y,h+.14)
    y[mask] += .08*x[mask]


def suspension():
    yield 'bar',block(-1.77,1.77,61,61.44,-.2,.2)
    for s in (-1,1):
        x = s*1.23
        l,r = sorted((.72*s,1.63*s))
        yield 'hanger',cut_stock([l,x-.16,x+.16,r],[58.1,58.5,61,61.44,61.8],
                                 [-1.63,-.36,-.2,.2,.36,1.63],lambda i,j,k:
                                 j==0 or (i==1 and 1<=k<=3 and not (j==2 and k==2)))
        yield 'return',block(-.72,.72,58.1,58.5,l,r)
    for role,m in sorin():
        yield role,m.apply_translation([0,18,0])


def tower(offset):
    for i in range(4):
        r = 12-.65*i
        yield 'ishi',block(-r,r,i*.25,(i+1)*.25,-r,r)
    yield from mast(offset)
    yield from suspension()
    for i in range(7):
        a,y = 8.5-.75*i,1+8*i
        for z in (-a,a):
            yield from wedged_bent(a,z,y,y+4)
        for x in (-a,a):
            yield 'nuki',block(x-.1,x+.1,y+3.35,y+3.61,-a+.2,a-.2)
        for j in range(4):
            turn = rotation_matrix(j*pi/2,[0,1,0])
            for role,m in front(a,y):
                yield role,m.apply_transform(turn)
        if i<6:
            yield from transfer(a,y)
            yield from sori(a+3.2,a+3.2,4.1,1.65,y+6,7)
        else:
            yield from sori(a+3.2,a+3.2,a+2.52,2.94,y+6,14)


def members():
    for x in (-19,19):
        for role,m in tower(2 if x>0 else 0):
            yield role,m.apply_translation([x,0,0])
