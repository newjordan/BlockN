"""Kōfu Hi — speculative mountain signal tenshu. Metres, Y up."""
from math import pi
import numpy as np
from .tenshukaku import ishigaki, chutes, deck, walls, stair, hafu
from .kigumi import wedged_bent, tokyo, sori
from .woolhall import block, cut_stock
from .mino import sleeve
from .bonsho import rod
from .yamagata_hana import spin


def lintel(t=.12):
    """Paired through tenons, wedges driven from opposite faces."""
    grid = [-1.6,-1.48,-1.24,1.24,1.48,1.6]
    yield 'lintel',cut_stock(grid,[1.2,1.6],[-.26,-.14,.14,.26],
                             lambda i,j,k: k!=1 or i not in (1,3))
    for s in (-1,1):
        post = cut_stock([-.24,-.12,-.05,.05,.12,.24],[-5.2,1.2,1.6,1.76,1.96],
                         [-.26,-.14,.14,.26],lambda i,j,k: not j or
                         k==1 and 0<i<4 and (i,j)!=(2,2))
        key = block(-.05,.05,1.6,1.76,-.48,.48)
        for role,m in [('jamb',post),('tusk',key)]:
            x,y,z = m.vertices.T
            y[y==1.76] += s*t*z[y==1.76]
            x += s*1.36
            yield role,m
        yield 'bush',sleeve(.16,.104,.19,False,True).apply_translation([s*1.04,0,0])
        yield 'hanger',block(s*1.04-.08,s*1.04+.08,.19,1.2,-.19,.19)
    yield 'amber',block(-1.12,1.12,-5.2,.25,1.16,1.28)
    for j in range(15):
        x = (j-7)*.15
        yield 'renji',block(x-.02,x+.02,-5.2,.25,1.12,1.16)


def shutter():
    yield 'shaft',rod([-1.12,0,0],[1.12,0,0],.1)
    for s in (-1,1):
        x = .68*s
        for lo,hi in [(-3.2,-.1),(.1,.7)]:
            yield 'strap',block(x-.06,x+.06,lo,hi,-.07,.07)
    yield 'ballast',block(-.85,.85,.7,1,-.18,.18)
    for j in range(20):
        y = -3.2+.15*j
        yield 'red' if j in (0,19) else 'ink',block(-.94,.94,y,y+.15,-.14,-.07)
        w = .68**2-(y+1.775)**2
        if w>0:
            yield 'shachi',block(-w**.5,w**.5,y,y+.15,-.16,-.14)


def ring(builder):
    for i in range(4):
        for j in (-1,0,1):
            parts = ((r,m.apply_translation([3.2*j,28.2,-5.4])) for r,m in builder())
            yield from spin(parts,i*pi/2)


def members():
    yield from ishigaki()
    yield from chutes()
    for x in (-2.5,2.5):
        yield 'shinbashira',block(x-.4,x+.4,3,31.7,-.4,.4)
    for k in range(5):
        a,b,y = 10-k,8-.5*k,7+4*k
        yield from stair(y-4,(-1)**k)
        yield from deck(a+.2,b+.2,y,b+.7 if k else b+.2)
        if k==4:
            break
        yield from walls(a,b,y,k)
        for z in (-b,-2.8,2.8,b):
            yield from wedged_bent(a,z,y,y+3.18)
            yield 'keta',block(-a-.2,a+.2,y+3.18,y+3.52,z-.2,z+.2)
            if not k:
                for x in (-a,-5,5,a):
                    yield 'cellarpost',block(x-.22,x+.22,3,6.18,z-.22,z+.22)
                yield 'sleeper',block(-a-.2,a+.2,6.18,6.52,z-.2,z+.2)
        for s in (-1,1):
            for x in np.linspace(-a,a,11):
                yield from tokyo(x,y+3.52,s*b,s)
        yield from sori(a+2,b+2,2.55,1.28,y+3.97,rows=20)
        if k in (0,2):
            yield from hafu(-b-2,y+4.22,k==2)
    yield 'landing',block(-1.5,.1,22.88,23,-2.4,2.4)
    yield from ring(lintel)
    for i in range(4):
        def eave():
            yield 'red',block(5.05,5.75,23,30.2,-5.75,-5.05)
            yield 'keta',block(-5.05,5.75,30.2,30.6,-5.7,-5.1)
            for x in (-4,-3.2,-2.4,-.8,0,.8,2.4,3.2,4):
                yield 'pad',block(x-.14,x+.14,29.8,30.2,-5.65,-5.15)
                yield from tokyo(x,30.6,-5.4,-1)
        yield from spin(eave(),i*pi/2)
    yield from sori(8,8,5,2.9,31.1,rows=24)
    yield 'crown',block(-3,3,31.7,32.2,-.38,.38)
    for s in (-1,1):
        yield 'tsuka',block(s*2.5-.22,s*2.5+.22,32.2,36.1,-.22,.22)
        for i in range(40):
            for j in range(12):
                m = block(-3.2+.16*i,-3.04+.16*i,34.05,34.24,*sorted((s*.25*j,s*.25*(j+1))))
                m.vertices[:,1] += .75*(3-abs(m.vertices[:,2]))
                yield 'cap',m
        for j in range(9):
            x = s*(2.9+.011*j*j)
            yield 'shachi',block(x-.24,x+.24,36.9+.15*j,37.05+.15*j,-.25,.25)
    yield 'munagi',block(-3.2,3.2,36.1,36.3,-.2,.2)
    yield 'ridge',block(-3.4,3.4,36.3,36.9,-.25,.25)
    yield from ring(shutter)
