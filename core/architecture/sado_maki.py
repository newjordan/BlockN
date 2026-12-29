"""Sado festival of the gold seam. Imagined paired winding towers, metres Y up.
Indexed display settings, not a conjugate power transmission model.
"""
import numpy as np
from math import pi, sin, cos
from .chichibu import spin
from . import sanmon
from .kigumi import block, wedged_bent, tokyo, sori
from .nagahama import roof, SIGNS
from .woolhall import cut_stock


def rotor(lantern):
    # Square spindle with a continuous sunken feather on its east face.
    z = [-.24,-.08,.08,.24]
    yield 'spindle',cut_stock([-.24,.17,.24],[0,5],z,lambda i,j,k:not(i and k==1))
    yield 'feather',block(.17,.33,0,5,-.08,.08)
    loc = [0,.75,round(1.5*cos(pi/6),10),1.5]
    holes = {(round(1.5*cos(j*pi/6),10),round(1.5*sin(j*pi/6),10)) for j in range(12)}

    def plate(r,y,h,bored=False):
        grid = {-r,r,*z,.33}
        if bored:
            grid.update(s*a+t*.1 for s in SIGNS for a in loc for t in SIGNS)
        xs = sorted(grid)
        mid = [(a+b)/2 for a,b in zip(xs,xs[1:])]
        def solid(i,j,k):
            x,w = mid[i],mid[k]
            return not (abs(x)<.24 and abs(w)<.24 or .24<x<.33 and abs(w)<.08 or
                        bored and any(abs(x-a)<.1 and abs(w-b)<.1 for a,b in holes))
        return cut_stock(xs,[y,y+h],xs,solid)

    if lantern:
        for y in (.5,1.8):
            yield 'cheek',plate(1.75,y,.3,True)
        for x,w in sorted(holes):
            yield 'stave',block(x-.1,x+.1,.43,2.17,w-.1,w+.1)
    else:
        yield 'boss',plate(.65,.92,.76)
        for j in range(12):
            m = block(.65,1.62,1,1.6,-.15,.15).apply_transform(spin(j*pi/6))
            for v in m.vertices:
                if max(abs(v[0]),abs(v[2]))<1:
                    # Extend along tooth axis until flush against square hub.
                    k = 0 if abs(v[0])>abs(v[2]) else 2
                    d = (cos(j*pi/6),0,-sin(j*pi/6))
                    v[:] += ((.65*(1 if d[k]>0 else -1)-v[k])/d[k])*np.array(d)
            yield 'cog',m
    yield 'drum',plate(.56,2.4,1.2)
    for j in range(10):
        yield 'rope',cut_stock([-.62,-.56,.56,.62],[2.49+j*.1,2.585+j*.1],
                               [-.62,-.56,.56,.62],lambda i,j,k:(i,k)!=(1,1))
    yield 'bar',block(-1.37,1.37,5,5.21,-.11,.11)


def pair(angle):
    for s in SIGNS:
        for role,m in rotor(s<0):
            yield role,m.apply_transform(spin(angle if s<0 else pi/12-angle)).apply_translation([1.5*s,0,0])


def tower(n):
    yield from pair(n*pi/36)
    for i in range(48):
        yield 'board',block(i/4-6,i/4-5.75,-.25,0,-6,6)
    for j in range(3):
        r,h = 5-j,8+j*5
        for z in (-r,-r/2,0,r/2,r):
            yield from wedged_bent(r,z,0 if not j else h-5.85,h)
            for s in SIGNS:
                yield from tokyo(s*r,h,z,1 if z>=0 else -1)
                if abs(z)==r:
                    for k in range(9):
                        x = s*(k+.5)*r/9
                        yield 'gold',block(x-.11,x+.11,h-1.6,h-.65,z-.11,z+.11)
        for s in SIGNS:
            yield 'keta',block(s*r-.22,s*r+.22,h+.64,h+.94,-r-.7,r+.7)
        for w in (-r,0,r):
            yield 'beam',block(-r-.22,r+.22,h+.94,h+1.19,w-.14,w+.14)
            for x in ((-r,0,r) if j==2 else (-r,r)):
                top = h+.92+(4.8*(1-abs(x)/5)**1.55 if j==2 else
                              2.3*(.48*2/3.4+.52*(2/3.4)**2))
                yield 'strut',block(x-.13,x+.13,h+1.19,top,w-.13,w+.13)
        if j<2:
            yield from sori(r+2,r+2,3.4,2.3,h+.92,14)
            for k in range(32):
                yield 'board',block(r*(k/16-1),r*((k+1)/16-1),h-.86,h-.65,-r,r)
        else:
            yield from roof(5,5,h+.92,4.8,27,48)


def members():
    yield 'ishi',block(-21,21,-1,15,45,72)
    for role,m in sanmon.members():
        yield role,m.apply_translation([0,15,58])
    for n in range(3):
        z,h = n*18,5*n
        yield 'ishi',block(-21,21,-1,h-.25,z-9,z+9)
        for i in range(25):
            a = z-9+i*.32
            yield 'tread',block(-3,3,h-.25,h+i*.2,a,a+.32)
        yield 'landing',block(-3,3,h-.25,h+5,z-1,z+9)
        for s in SIGNS:
            for role,m in tower(n):
                yield role,m.apply_translation([s*11,h,z])
