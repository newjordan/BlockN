"""Kanazawa winter audience palace. Interpretive yukitsuri rig, metres Y up."""
from math import cos, sin, pi
import numpy as np
from .woolhall import cut_stock
from .kigumi import block
from .hida import timber
from .garan import slope, gallery


def crown():
    # Two reductions: first the bearing shoulder, then a register inside
    # the cap. Orthogonal oak bars cross the two necks at different levels.
    a = [-.58,-.22,-.16,-.11,-.05,.05,.11,.16,.22,.58]
    h = [-1,0,.11,.21,.32,.43,.53,.64,.86]
    def neck(i,j,k):
        return max(abs(i-4),abs(k-4)) <= (3 if j==0 else 2 if j<4 else 1)
    def bore(i,j,k):
        return (j==2 and k==4) or (j==5 and i==4)
    yield 'neck',cut_stock(a,h,a,lambda i,j,k: neck(i,j,k) and not bore(i,j,k))
    yield 'collar',cut_stock(a,h,a,lambda i,j,k: 0<j<7 and not neck(i,j,k) and not bore(i,j,k))
    yield 'lower',block(-.79,.79,.11,.21,-.05,.05)
    yield 'upper',block(-.05,.05,.43,.53,-.79,.79)


def pine(height):
    yield 'islet',block(-3,3,-.8,0,-3,3)
    yield 'pole',block(-.22,.22,0,height-1,-.22,.22)
    for role,m in crown():
        yield role,m.apply_translation([0,height,0])
    for i in range(40):
        t = i*pi/20
        x,z = cos(t),sin(t)
        r = 4.7+.55*sin(5*t)+.28*cos(9*t)
        y = 3+.9*cos(3*t)
        u = .58/max(abs(x),abs(z))
        yield 'rope',timber((u*x,height+.31,u*z),(r*x,y,r*z),.036)
        yield 'bough',timber((0,1.3,0),(r*x,y,r*z),.085)
        for j in range(3):
            d = r*(1-.23*j)
            v = y+j*1.47
            if j:
                yield 'bough',timber((0,v-1,0),(d*x,v,d*z),.068)
            for s in (-1,1):
                yield 'needle',timber((d*x,v,d*z),((d-.65)*x+s*.52*z,v+.43,(d-.65)*z-s*.52*x),.19)
                yield 'snow',timber((d*x,v+.27,d*z),((d-.65)*x+s*.52*z,v+.7,(d-.65)*z-s*.52*x),.11)


def hall(rise):
    yield 'base',block(-12,12,-.8,.8,-8,8)
    for i in range(80):
        x = -12+i*.3
        yield 'board',block(x,x+.3,.8,1,-8,8)
    for x in range(-10,11,4):
        for z in (-6,-2,2,6):
            yield 'post',block(x-.22,x+.22,1,rise-.8,z-.22,z+.22)
            for j in range(3):
                w = .4+j*.36
                y = rise-.8+j*.24
                yield 'bracket',block(x-w,x+w,y,y+.24,z-.21,z+.21)
        yield 'tie',block(x-.16,x+.16,rise-.08,rise+.24,-9,9)
    for z in (-6,-2,2,6):
        yield 'plate',block(-13,13,rise-.36,rise-.08,z-.17,z+.17)
    for z in (-6,6):
        for x in range(-10,10):
            if z>0 and -2<=x<2:
                continue
            yield 'paper',block(x,x+1,1,rise-.9,z-.04,z+.04)
            for i in range(5):
                u = x+i*.2
                yield 'renji',block(u,u+.044,1,rise-.9,z-.09,z+.09)
            for i in range(1,10):
                y = 1+i*(rise-1.9)/10
                yield 'sill',block(x,x+1,y,y+.045,z-.1,z+.1)
    for i in range(5):
        yield 'tread',block(-2,2,-.8,1-.2*i,8+i*.36,8.36+i*.36)
    def pitch(x,z):
        d = np.maximum(abs(z),abs(x)-4)
        return rise+.26+.071*(9-d)**2+.85*(x*z/117)**4
    for i in range(104):
        x = -13+i*.25
        for k in range(72):
            z = -9+k*.25
            yield slope('kawara' if k in (0,71) or i in (0,103) else 'frost',x,x+.25,z,z+.25,pitch,.18)
    yield "spine",block(-10.2,10.2,rise+.24,rise+.46,-.14,.14)
    for x in range(-12,13):
        for z in range(-8,9):
            yield 'rafter',timber((x,pitch(x,z)-.1,z),(x,pitch(x,z+1)-.1,z+1),.1)
        if abs(x)<=10:
            yield "king",block(x-.09,x+.09,rise+.46,float(pitch(x,0)),-.09,.09)
    yield 'ridge',block(-4.3,4.3,rise+6,rise+6.47,-.19,.19)


def members():
    yield 'pond',block(-48,48,-1,-.75,-12,38)
    for x in (-32,0,32):
        for role,m in hall(9 if not x else 6):
            yield role,m.apply_translation([x,0,0])
    for a in (-20,12):
        for role,m in gallery(a,a+8):
            yield role,m.apply_translation([0,1,0])
        yield "base",block(a,a+8,-.8,.78,-2,2)
    for i in range(-2,3):
        for role,m in pine(18-2*abs(i)):
            yield role,m.apply_translation([16*i,0,16])
    for x in (-24,-8,8,24):
        for role,m in pine(12):
            yield role,m.apply_translation([x,0,29])
