"""Tsugaru fan procession at a great gate. Exhibition-scale conjecture, metres Y up."""
from math import sin, cos, pi
import numpy as np
from .garan import place
from .sanmon import members as gate
from .mino import sleeve
from .woolhall import block, cut_stock

SITES = [(x,z) for z in (-20,-9,2) for x in (-22,0,22)]


def foot(w=.08):
    """Twin haunches leave a full-height central web; independent fore/aft pegs."""
    X = [-1.5,-.6,-.39-w,-.39+w,-.18,.18,.39-w,.39+w,.6,1.5]
    Y = [2,2.24,2.4,2.64]
    Z = [-.48,-.24,.24,.48]
    def socket(i,k):
        return k==1 and i in (1,2,3,5,6,7)
    def bore(i,j):
        return j==1 and i in (2,6)
    yield 'sole',cut_stock(X,Y,Z,lambda i,j,k:not (socket(i,k) or bore(i,j)))
    yield 'standard',cut_stock([-.72,*X[1:-1],.72],[*Y,4.28],[-.33,-.24,.24,.33],
                               lambda i,j,k:j==3 or socket(i,k) and not bore(i,j))
    for i in (2,6):
        yield 'peg',block(X[i],X[i+1],2.24,2.4,-.64,.64)


def ring(width,inner,outer,drive=False,case=False):
    m = sleeve(width,inner,outer,drive,case)
    m.vertices[:] = m.vertices[:,[1,2,0]]+[0,5,0]
    return m


def cart():
    for s in (-1,1):
        yield from place(foot(),0,2*s)
        yield 'bearing',ring(.66,.41,.72,case=True).apply_translation([0,0,s*2])
        yield 'axle',sleeve(8,.05,.16).apply_translation([0,.9,2*s])
        yield 'bolster',block(-3.4,3.4,1.06,1.8,s*2-.4,s*2+.4)
        for t in (-1,1):
            yield 'wheel',sleeve(.44,.16,.9).apply_translation([3.7*t,.9,2*s])
    for i in range(40):
        yield 'deck',block(i*.2-4,i*.2-3.8,1.8,2,-3,3)


def gore(a,b,r,R,z,Z):
    m = block(a,b,r,R,z,Z)
    for v in m.vertices:
        v[:2] = v[1]*sin(v[0]),5+v[1]*cos(v[0])
    return m


def fan():
    yield 'arbor',block(-.24,.24,4.76,5.24,-2.56,2.56)
    for s in (-1,1):
        yield 'journal',ring(.9,.24,.4,drive=True).apply_translation([0,0,s*2])
    yield 'boss',ring(1.2,.24,1.2,drive=True)
    # Double skin, a rising disc above three scalloped wave crests.
    for j in range(48):
        a,b = (j-24)*pi/72,(j-23)*pi/72
        for k in range(16):
            r = 1.2+k*.5
            paint = 'sun' if ((j-23.5)/8)**2+((k-10)/4)**2<1 else 'paper'
            if k<6+1.6*sin(j*pi/8):
                paint = ('sea','foam','indigo')[int(k-1.6*sin(j*pi/8))%3]
            if k==15 or j in (0,47):
                paint = 'gold'
            for z in (-.64,.6):
                yield paint,gore(a,b,r,r+.5,z,z+.04)
        for r in (1.2,4.2,7.2,9.12):
            yield 'hoop',gore(a,b,r,r+.08,-.6,.6)
        if not j%2 or j==47:
            for r,R in ((1.28,4.2),(4.28,7.2),(7.28,9.12)):
                yield 'splint',gore(a,a+.009,r,R,-.6,.6)


def pivots():
    for i,(x,z) in enumerate(SITES):
        yield i,np.array([x,5,z]),[0,0,1]


def stroke(time,i):
    return .36*np.sin(time*pi/2)*np.cos(time*pi/4-i*pi/3)


def moving():
    for x,z in SITES:
        yield from place(fan(),x,z)


def members():
    yield 'court',block(-34,34,-.5,0,-26,32)
    yield from place(gate(),0,20)
    for x,z in SITES:
        yield from place(cart(),x,z)
    yield from moving()
