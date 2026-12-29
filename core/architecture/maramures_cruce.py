"""Cruce — imagined Maramureș processional church. Y up, metres."""
from math import pi, tan, sin, cos
from itertools import product
import numpy as np
from .woolhall import block, cut_stock, brace


def scarf(depth=.2):
    """Opposed descending splays separated by a rising table; two vertical dogs."""
    if not .1 <= depth <= .3:
        raise ValueError('table depth')
    xs = [-2,-1.2,-1,-.8,-.6,.6,.8,1,1.2,2]
    zs = [-.48,-.1,.1,.48]
    heights = [.5+depth]+[.5-depth]*4+[.5+depth]*4+[.5-depth]
    for left in (True,False):
        grid = [-5,*xs] if left else [*xs,5]
        def keep(i,j,k):
            a = i-int(left)
            return a in (-1,9) or j==int(not left) and not (k==1 and a in (2,6))
        m = cut_stock(grid,[0,.5,1],zs,keep)
        for p in m.vertices:
            if p[1]==.5 and p[0] in xs:
                p[1] = heights[xs.index(p[0])]
        yield 'west' if left else 'east',m
    for x in (-.9,.9):
        yield 'dog',block(x-.1,x+.1,0,1,-.1,.1)


def ring(y,h,a,b,n=32):
    """Mitered frustum course. Radii measured to flats."""
    for i in range(n):
        m = block(a-.08,a,y,y+h,-1,1)
        v = m.vertices
        v[v[:,1]>y+h/2,0] += b-a
        v[:,2] *= v[:,0]*tan(pi/n)
        c,s = cos(2*pi*i/n),sin(2*pi*i/n)
        yield m.apply_transform([[c,0,-s,0],[0,1,0,0],[s,0,c,0],[0,0,0,1]])


def needle(r,h,n):
    for i in range(n):
        def radius(j):
            return .14+(r-.14)*(1-j/n)**1.45
        for m in ring(i*h/n,h/n,radius(i),radius(i+1),16):
            yield 'patina' if i in (0,1,n-3) else 'kawara',m
    yield 'gold',block(-.1,.1,h-.5,h+2,-.1,.1)
    yield 'gold',block(-.85,.85,h+.98,h+1.16,-.09,.09)


def tower():
    yield 'ishi',block(-10,10,0,1.6,-10,10)
    for s in (-1,1):
        for j in range(66):
            y = 1.6+.4*j
            yield 'log',block(-10,10,y,y+.4,s*9.7-.3,s*9.7+.3)
            gap = 2 if j<16 else 0
            for t in (-1,1):
                yield 'log',block(s*9.7-.3,s*9.7+.3,y,y+.4,*sorted([gap*t,9.4*t]))
        for i in range(-8,9,4):
            yield 'mast',block(i-.34,i+.34,1.6,28,8*s-.34,8*s+.34)
    for y,w in [(28,10),(38,10.8)]:
        yield 'rim',block(-w,w,y,y+.6,-w,w)
        for s,i in product((-1,1),range(-9,10)):
            yield 'gold',block(i-.13,i+.13,y+.1,y+.45,s*w-.08,s*w+.08)
    for i,j in product(range(-9,10,3),repeat=2):
        if max(abs(i),abs(j))!=9:
            continue
        yield 'mast',block(i-.3,i+.3,28.6,38,j-.3,j+.3)
        for s in (-1,1):
            if abs(j)==9 and abs(i+s)<=9:
                yield 'brace',brace(i+s*1.4,36,j,-s*1.4,2)
            if abs(i)==9 and abs(j+s)<=9:
                m = brace(j+s*1.4,36,0,-s*1.4,2)
                yield 'brace',m.apply_transform([[0,0,-1,i],[0,1,0,0],[1,0,0,0],[0,0,0,1]])
    yield 'yoke',block(-.55,.55,36.8,38,-8.7,8.7)
    for i in range(30):
        profile = [3.7,3.75,3.5,3.25,3.1,3]+list(np.linspace(2.9,2,19))+[1.9,1.8,1.65,1.4,1,.4]
        for m in ring(30.8+i*.2,.2,*profile[i:i+2]):
            yield 'bronze' if i not in (2,7,22) else 'gold',m
    yield 'iron',block(-.27,.27,29.7,36.8,-.27,.27)
    yield from ((role,m.apply_translation([0,38.6,0])) for role,m in needle(6.7,30,72))
    for x,z in product((-7.5,7.5),repeat=2):
        yield 'log',block(x-1.85,x+1.85,38.6,41,z-1.85,z+1.85)
        for role,m in needle(2.6,11,32):
            yield role,m.apply_translation([x,41,z])


def pitch(z):
    return 27-1.65*min(z,9)-.45*max(z-9,0)


def members():
    yield 'green',block(-48,48,-.4,0,-20,20)
    for role,m in tower():
        yield role,m.apply_translation([-30,0,0])
    for j in range(8):
        yield 'tread',block(-44+j*.5,-43.5+j*.5,0,.2*(j+1),-3,3)
    for z in (-9,-5,5,9):
        yield 'ishi',block(-20,40,0,.4,z-.64,z+.64)
        for x in range(-15,40,10):
            for role,m in scarf():
                yield role,m.apply_translation([x,.4,z])
    for j in range(48):
        yield 'board',block(-20,40,1.4,1.6,-9.6+j*.4,-9.2+j*.4)
    for x in range(-20,41,5):
        a,b = max(x-.28,-20),min(x+.28,40)
        yield 'tie',block(a,b,11,11.4,-9.4,9.4)
        king = cut_stock([a,b],[11.4,26.45],[-.22,0,.22],lambda *_: True)
        for p in king.vertices:
            if p[1]>12:
                p[1] = pitch(abs(p[2]))-.55
        yield 'king',king
        for s in (-1,1):
            for z in (5*s,9*s):
                yield 'mast',block(a,b,1.6,11,z-.3,z+.3)
            seat = cut_stock([a,b],[11.4,12],[-.3,0,.3],lambda *_: True)
            seat.apply_translation([0,0,9*s])
            for p in seat.vertices:
                if p[1]>11.5:
                    p[1] = pitch(abs(p[2]))-.55
            yield 'seat',seat
            for i in range(13):
                m = block(a,b,-.55,0,*sorted([s*i,s*(i+1)]))
                for p in m.vertices:
                    p[1] += pitch(abs(p[2]))
                yield 'rib',m
            if x==40:
                continue
            for j in range(23):
                y = 1.6+.4*j
                gap = 1.2 if 8<=j<18 else 0
                for t in (-1,1):
                    yield 'log',block(*sorted([x+2.5+t*gap,x+2.5+t*2.2]),y,y+.4,s*9-.22,s*9+.22)
            for k in range(9):
                u = x+1.4+.275*k
                yield 'gold',block(u,u+.07,4.8,8.8,s*9-.06,s*9+.06)
            for k in range(4):
                u = x+.65+k*1.2
                yield 'bench',block(u,u+.48,1.6,2.08,*sorted([s*1.4,s*4.4]))
                yield 'back',block(u,u+.1,2.08,2.7,*sorted([s*1.4,s*4.4]))
            for j,k in product(range(26),range(20)):
                u = x+.25*k
                m = block(u,u+.25,0,.16,*sorted([s*j*.5,s*(j+1)*.5]))
                for p in m.vertices:
                    p[1] += pitch(abs(p[2]))
                yield 'shake' if j%2 else 'slate',m
    for j in range(50):
        z = -12.5+j*.5
        yield 'gable',block(40,40.2,1.6 if abs(z+.25)<9.5 else 10.3,
                            pitch(max(abs(z),abs(z+.5))),z,z+.5)
