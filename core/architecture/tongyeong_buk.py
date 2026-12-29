"""Buk signal quay, imagined Korean naval palace. Static, metres, Y up."""
from math import pi, cos, sin, tan
import numpy as np
from .akita import rod
from .garan import place
from .kigumi import block, solid, _U, _V, _W, sori, mitesaki
from .woolhall import cut_stock


T = tan(pi/8)


def hoop():
    """Eight mitres, each flat split for a top-driven pine expansion key."""
    r = 1.68-.42*_W
    k = .055+.085*_V
    for i in range(8):
        c,s = cos(i*pi/4),sin(i*pi/4)
        for role,a,b in [('left',-r*T,-k),('wedge',-k,k),('right',k,r*T)]:
            x = a+(b-a)*_U
            yield role,solid(np.column_stack((c*x+s*r,.36*_V,s*x-c*r)))


def beacon():
    """Fork receives the full-width bed; the drum bears on both ends."""
    yield 'fork',cut_stock([-.54,.54],[0,2,2.48],[-.5,-.24,.24,.5],
                          lambda i,j,k:not (j and k==1))
    yield 'bed',block(-1.72,1.72,2,2.48,-.24,.24)
    for h in (2.48,4.56):
        for role,m in hoop():
            yield role,m.apply_translation([0,h,0])
    for i in range(8):
        a = i*pi/4
        c,s = cos(a),sin(a)
        for j in range(8):
            r = 1.49-.12*_W
            x = r*T*((j+_U)/4-1)
            yield 'red' if j%2 else 'scarlet',solid(np.column_stack((c*x+s*r,2.84+1.72*_V,s*x-c*r)))
            def eye(n,h):
                u = 1.53*T*(n/4-1)
                return (c*u+s*1.53,h,s*u-c*1.53)
            yield 'lace',rod(eye(j,2.77 if j%2 else 4.63),eye(j+1,4.63 if j%2 else 2.77),.026)
    yield 'hide',rod((0,4.92,0),(0,5,0),1.63)
    for j in range(32):
        x,z = 1.46*cos(j*pi/16),1.46*sin(j*pi/16)
        yield 'stud',rod((x,5,z),(x,5.07,z),.06)


def tower(levels):
    for level in range(levels):
        h,w = 1+9*level,12-2*level
        top = level==levels-1
        for i in range(-4*w,4*w):
            yield 'board',block(i/4,(i+1)/4,h-.2,h,-w,w)
        for i in range(-w,w+1,2):
            yield 'joist',block(i-.21,i+.21,h-.6,h-.2,-w,w)
            for side in (-1,1):
                z = side*w
                yield 'red',block(i-.32,i+.32,h,h+5.8,z-.32,z+.32)
                yield from mitesaki(i,h+5.8,z,side)
                if abs(i)<w:
                    yield 'red',block(z-.32,z+.32,h,h+7.6,i-.32,i+.32)
                if i<w:
                    for j in range(8):
                        x = i+j/4
                        yield 'jade',block(x,x+.09,h,h+1.1,z-.07,z+.07)
                    yield 'rail',block(i,i+2,h+1.1,h+1.26,z-.12,z+.12)
                    for j in range(5):
                        x = i+j*.4
                        yield 'stud' if j==2 else 'blue',block(x,x+.4,h+5.48,h+5.79,z-.15,z+.15)
            if abs(i)<=w-2:
                yield 'tie',block(i-.25,i+.25,h+7.6,h+8.4,-w-1,w+1)
        for turn in range(4):
            yield from place([('jade',block(-w-.4,w+.4,h+7.6,h+8,-w-.32,-w+.32))],0,0,turn)
        for x in (-5,0,5):
            for role,m in beacon():
                yield role,m.apply_translation([x,h,0])
        yield from sori(w+3,w+3,w+2.95 if top else 5,6 if top else 2.6,h+7,rows=16 if top else 8)
        if top:
            yield 'spire',rod((0,h+8.4,0),(0,h+20,0),.2)
            for j in range(7):
                y = h+13+j*.36
                yield 'stud',rod((0,y,0),(0,y+.2,0),.8-.09*j)
            for j in range(25):
                t = (j+_U)/25
                yield 'red' if j<15 else 'blue',solid(np.column_stack((6*t,h+17+3*_V-1.4*t,np.sin(9*t)*.42+.05*_W)))


def members():
    yield 'sea',block(-94,94,-1.4,-1,-34,32)
    for i in range(-2,3):
        x,z = i*32,12-8*abs(i)
        yield 'ishi',block(x-14,x+14,-1,.4,z-14,z+14)
        yield from place(tower(4-abs(i)),x,z)
        if i<2:
            for j in range(16):
                u = x+12+j*.5
                yield 'board',block(u,u+.5,.8,1,min(z,z+8 if i<0 else z-8),max(z,z+8 if i<0 else z-8))
            for v in (z+1,z+7) if i<0 else (z-1,z-7):
                yield 'beam',block(x+12,x+20,.4,.8,v-.25,v+.25)
