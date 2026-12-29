"""Nara Susudori — conjectural lampblack cloister, metres Y up.
Circular sweeps keep the collecting surface over the oil wicks as it rocks.
"""
import numpy as np
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .woolhall import cut_stock
from .mino import sleeve
from .bonsho import rod


H = 3.6
BAYS = range(-12,13,4)
SITES = [(0,-24),(24,0),(0,24),(-24,0)]


def stock(rake=.08):
    """Cross pin slopes through fork and dropped bearing tongue along X."""
    X = [-.32,-.14,.14,.32]
    Y = [2.56,2.74,2.86,3.06]
    Z = [-.36,-.06,.06,.36]
    fork = cut_stock(X,[0,*Y],Z,lambda i,j,k: not j or i!=1 and (j,k)!=(2,1))
    tongue = cut_stock(X,Y+[3.24],Z,lambda i,j,k: j==3 or i==1 and (j,k)!=(1,1))
    peg = block(-.51,.51,2.74,2.86,-.06,.06)
    for name,m in [('fork',fork),('tongue',tongue),('peg',peg)]:
        x,y,_ = m.vertices.T
        mask = (y==2.74)|(y==2.86)
        y[mask] += rake*x[mask]
        yield name,m
    yield 'pillow',sleeve(.64,.165,.36,False,True).apply_translation([0,H,0])


def rocker():
    yield 'arbor',block(-1.98,1.98,-.1,.1,-.1,.1)
    for x in (-1.66,1.66):
        yield 'journal',sleeve(.64,.1,.16,True).apply_translation([x,0,0])
    for x in (-1.18,1.18):
        yield 'socket',sleeve(.16,.1,.2,True,True).apply_translation([x,0,0])
        yield 'hanger',block(x-.08,x+.08,-1.5,-.2,-.09,.09)
    # Radial seams; central facet is horizontal at rest.
    for i in range(-10,11):
        m = block(-1.26,1.26,1.5,1.58,-.5,.5)
        _,r,u = m.vertices.copy().T
        a = (i+u)*.06
        m.vertices[:,1] = -r*np.cos(a)/np.cos(.03)
        m.vertices[:,2] = r*np.sin(a)/np.cos(.03)
        # Increasing radius points down: restore outward winding.
        m.invert()
        yield 'soot' if abs(i)<7 else 'clay',m


def wing():
    for i in range(80):
        x = -16+i*.4
        yield 'board',block(x,x+.4,-.24,0,-8,8)
    for x in BAYS:
        for s in (-1,1):
            yield from place(stock(),x+s*1.66,0)
        yield 'hearth',block(x-1.24,x+1.24,0,1.12,-.51,.51)
        for a in np.linspace(x-.96,x+.96,5):
            yield 'bowl',rod([a,1.12,0],[a,1.32,0],.21)
            yield 'wick',rod([a,1.32,0],[a,1.43,0],.035)
            yield 'amber',rod([a,1.43,0],[a,1.69,0],.055)
    for x in range(-14,15,4):
        yield from place(wedged_bent(6,0,0,8),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,8,6*s,s)
        if abs(x)<=6:
            yield 'king',block(x-.15,x+.15,7.61,13.4,-.15,.15)
    for s in (-1,1):
        z = 6*s
        yield 'plate',block(-15,15,8.64,8.94,z-.17,z+.17)
        for h in (4.3,7.18):
            yield 'nuki',block(-14,14,h,h+.16,z-.1,z+.1)
        for j in range(140):
            x = -14+j*.2
            yield 'renji',block(x,x+.06,4.46,7.18,z-.05,z+.05)
    yield from sori(16,8,7.98,5,8.4,rows=15)
    yield 'ridge',block(-8.4,8.4,13.4,13.98,-.25,.25)


def lantern():
    """Three nested eaves terminate against progressively narrower light wells."""
    for level in range(3):
        b,h = 8-level*2,10+level*8
        for turn in range(4):
            def face():
                yield 'vermillion',block(-b-.32,-b+.32,0,h,-b-.32,-b+.32)
                yield 'tie',block(-b,b,h,h+.4,-b-.32,-b+.32)
                for x in range(-b,b,2):
                    yield from tokyo(x,h+.4,-b,-1)
                for x in np.arange(-b+.5,b-.4,.25):
                    yield 'renji',block(x,x+.09,h-4,h,-b-.08,-b+.08)
                yield 'sill',block(-b,b,h-4.24,h-4,-b-.15,-b+.15)
                yield 'plate',block(-b,b,h+1.04,h+1.32,-b-.2,-b+.2)
            yield from place(face(),0,0,turn)
        yield from sori(b+3,b+3,5.32 if level<2 else 6.98,5.8,h-.8,rows=12)
    yield 'spire',rod([0,0,0],[0,38,0],.29)
    for i in range(9):
        yield 'gold',rod([0,31+i*.72,0],[0,31.22+i*.72,0],1.34-i*.12)


def pivots():
    for turn,(x,z) in enumerate(SITES):
        axis = np.array([(1,0,0),(0,0,1),(-1,0,0),(0,0,-1)][turn])
        for a in BAYS:
            yield turn,np.array([x,H,z])+a*axis,axis


def moving():
    for turn,p,_ in pivots():
        for r,m in place(rocker(),p[0],p[2],turn):
            yield r,m.apply_translation([0,H,0])


def members():
    yield 'gravel',block(-34,34,-.65,-.24,-34,34)
    yield 'court',block(-16,16,-.24,0,-16,16)
    yield from lantern()
    for turn,(x,z) in enumerate(SITES):
        yield from place(wing(),x,z,turn)
    yield from moving()
