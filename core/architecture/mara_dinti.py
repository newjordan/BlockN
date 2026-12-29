"""Dinți — speculative Maramureș pilgrimage church and open bell tower. Y up, m."""
from itertools import product
from math import pi
from trimesh.transformations import rotation_matrix
from .woolhall import cut_stock, block, brace
from .mara_choir import roof, bell


def crib(r, bite=.22):
    """Two standing teeth per lap, separated by a square draw-pin land."""
    if r<3 or not .12<=bite<=.32:
        raise ValueError('oak lap dimensions')
    offsets = [-.6,-.48,-.24,-.1,.1,.24,.48,.6]
    run = [-r-1.1, *(s*r+d for s in (-1,1) for d in offsets), r+1.1]
    h = [0,.5,.5+bite,1]
    for s in (-1,1):
        def lower(i,j,k):
            if i in (0,8,16):
                return True
            return not (i%8==4 and k==1) and (j==0 or j==1 and i%8 in (2,6))
        def upper(i,j,k):
            if k in (0,8,16):
                return True
            return not (k%8==4 and i==3) and (j==2 or j==1 and i not in (1,5))
        yield 'tooth',cut_stock(run,h,[-.6,-.1,.1,.6],lower).apply_translation([0,0,s*r])
        yield 'socket',cut_stock(offsets,h,run,upper).apply_translation([s*r,0,0])
    for x,z in product((-r,r),repeat=2):
        yield 'pin',block(x-.1,x+.1,0,1,z-.1,z+.1)


def tower():
    for level in range(5):
        r = 5.6-.4*level
        y = level*8
        for side in range(4):
            turn = rotation_matrix(side*pi/2,[0,1,0])
            yield 'post',block(-r-.36,-r+.36,y,y+7,r-.36,r+.36).apply_transform(turn)
            for sign in (-1,1):
                for j in range(2):
                    x = sign*(r-.45)*(1-j)
                    m = brace(x,y+j*3.5,r,sign*(2*j-1)*(r-.45),3.5)
                    if side%2 or level:
                        yield 'brace',m.apply_transform(turn)
            for j in range(12):
                x = -r+.5+j*(2*r-1)/12
                yield 'gold',block(x,x+.13,y+6,y+7,r-.11,r+.11).apply_transform(turn)
            yield 'sill',block(-r+.36,r-.36,y+5.8,y+6,r-.14,r+.14).apply_transform(turn)
        for role,m in crib(r):
            yield role,m.apply_translation([0,y+7,0])
    # Saddle the bell between two deep parallel girders below the top ring.
    for s in (-1,1):
        x = s*3.7
        yield 'beam',block(x-.3,x+.3,38.4,39,-3.64,3.64)
    for role,m in bell():
        yield role,m.apply_translation([0,37.9,0])
    for s in (-1,1):
        yield "sill",block(-6.8,6.8,40,40.4,s*4-.34,s*4+.34)
    for i in range(34):
        yield "board",block(-6.8+i*.4,-6.4+i*.4,40.4,40.6,-6.8,6.8)
    yield from roof(40.6,3,6.8,3.6,0,8)
    yield from roof(43.6,25,3.6,.25,0,62)
    yield 'gold',block(-.25,.25,68.6,72,-.25,.25)
    yield 'gold',block(-1.4,1.4,70,70.4,-.24,.24)


def nave():
    for s in (-1,1):
        for i in range(12):
            z = -10+4*i
            yield 'post',block(s*9-.3,s*9+.3,0,10,z-.3,z+.3)
            yield 'tie',brace(s*9,10,z,-s*9,12)
            if s==1:
                yield 'beam',block(-9.3,9.3,9.55,10,z-.32,z+.32)
            if i==11:
                continue
            for j in range(25):
                y = .4*j
                for a,b in ([(.3,3.7)] if j<8 or j>=19 else [(.3,1.25),(2.75,3.7)]):
                    yield 'log',block(s*9-.22,s*9+.22,y,y+.395,z+a,z+b)
            for k in range(5):
                yield 'glass',block(s*9-.07,s*9+.07,3.2,7.6,z+1.25+.3*k,z+1.54+.3*k)
        for i in range(36):
            x = i*.25
            a,b = sorted((s*x,s*(x+.25)))
            yield 'board',block(a,b,-.2,0,-10,34)
            for z in (-10,34):
                yield 'gable',block(a,b,4 if z<0 and i<7 else 0,22-(x+.25)*4/3,z-.18,z+.18)
        for j in range(32):
            for k in range(100):
                a,b = sorted((s*j*.34375,s*(j+1)*.34375))
                m = block(a,b,22.18,22.38,k*.5-13,k*.5-12.5)
                m.vertices[:,1] -= abs(m.vertices[:,0])*4/3
                yield 'copper' if j%10==9 else 'kawara',m
        for i in range(16):
            z = -6+i*1.8
            for j in range(18):
                x = s*(2+j*.32)
                yield 'seat',block(x-.16,x+.16,.6,.74,z,z+.65)
                yield 'back',block(x-.16,x+.16,0,1.36,z-.16,z)
    for i in range(-14,15):
        x = i*.54
        for j in range(17):
            w = .25 if (abs(i)%7+abs(j-8))%6 else .16
            yield ('gold' if j%4==0 or i%7==0 else 'red'),block(x-w,x+w,j*.52,j*.52+.5,28,28.3)


def members():
    for j in range(9):
        yield 'ishi',block(-20+j*.8,20-j*.8,-5.15+j*.55,-4.6+j*.55,-34+j*.8,44-j*.8)
    yield 'sill',block(-12,12,-.2,0,-25,-10)
    yield from nave()
    for role,m in tower():
        yield role,m.apply_translation([0,0,-18])
