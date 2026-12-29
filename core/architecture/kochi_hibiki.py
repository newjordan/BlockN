"""Kōchi Hibiki: suspended double-faced naruko gates. Festival concept, metres Y up."""
from math import pi
import numpy as np
from .garan import place
from .kigumi import sori, mitesaki
from .mino import sleeve
from .woolhall import block, cut_stock, brace
from .tahoto import tower

ROWS = range(-30,31,12)
LANES = (-6,0,6)


def lock(w=.09):
    """Hanging tie mortised onto a stepped head. Two drifts incline toward one another."""
    X = [-1.4,-.46,-.21-w,-.21+w,.21-w,.21+w,.46,1.4]
    Y = [12,12.3,12.5,12.7,12.9,13.2]
    Z = [-.7,-.31,.31,.7]
    def socket(i,k):
        return k==1 and 1<=i<=5
    def holes(i,j):
        return (i,j) in ((2,1),(4,3))
    def rake(m):
        x,y,z = m.vertices.T
        for a,s in ((12.4,1),(12.8,-1)):
            mask = np.abs(y-a)<.11
            y[mask] += s*.12*z[mask]
        return m
    yield 'cap',rake(cut_stock(X,Y,Z,lambda i,j,k:not(socket(i,k) or holes(i,j))))
    yield 'head',rake(cut_stock([-.6,*X[1:-1],.6],[11,*Y,13.42],[-.6,-.31,.31,.6],
                        lambda i,j,k:j==0 or socket(i,k) and not holes(i,j-1)))
    for i,j in ((2,1),(4,3)):
        yield 'drift',rake(block(X[i],X[i+1],Y[j],Y[j+1],-.98,.98))


def gate():
    for s in (-1,1):
        x = s*10
        for z in (-2,2):
            yield 'ishi',block(x-.94,x+.94,0,.6,z-.94,z+.94)
            yield 'pillar',block(x-.6,x+.6,.6,11,z-.6,z+.6)
            yield from place(lock(),x,z)
            yield 'knee',brace(x-s*.54,8,z,-3*s,4)
            yield from mitesaki(x,13.42,z,z//2)
        yield 'tie',block(x-.5,x+.5,11,12,-1.4,1.4)
        yield 'beam',block(-8.6,8.6,12,13.2,2*s-.7,2*s+.7)
        yield 'plate',block(-12,12,15.22,15.7,s*3.8-.25,s*3.8+.25)
        for i in range(81):
            a = i*.24-9.6
            yield 'baluster',block(a-.04,a+.04,13.42,14.6,2*s-.05,2*s+.05)
        yield 'lacquer',block(-10,10,14.6,14.74,2*s-.1,2*s+.1)
    for i in range(86):
        a = -8.6+i*.2
        yield 'deck',block(a,a+.2,13.2,13.42,-2.6,2.6)
    yield from sori(13,5,4.7,3.4,15.55,10)
    yield 'ridge',block(-8.4,8.4,18.95,19.45,-.33,.33)
    for x in LANES:
        yield 'hanger',block(x-.5,x+.5,11.6,12,-2,2)
        yield 'handle',block(x-.42,x+.42,10.6,11.6,-.18,.18)
        yield 'soundboard',block(x-2.5,x+2.5,4.8,10.6,-.18,.18)
        for s in (-1,1):
            z = s*.54
            yield 'pin',sleeve(5,.03,.11).apply_translation([x,10,z])
            for t in (-1,1):
                a = x+t*2.3
                yield 'eye',sleeve(.4,.11,.36,False,True).apply_translation([a,10,z])


def pivots():
    i = 0
    for z in ROWS:
        for x in LANES:
            for s in (-1,1):
                for d in (-1.4,0,1.4):
                    yield i,np.array([x+d,10,z+s*.54]),[-s,0,0]
                    i += 1


def stroke(time,i):
    # Sharp impact with a closed dwell; stagger voices within and between gates.
    return .88*np.maximum(0,np.sin(pi*time/2)**2-.12)*np.sin(pi*time+i*pi/23)**2


def moving():
    for i,p,axis in pivots():
        yield 'hub',sleeve(1.28,.12,.22,False,True).apply_translation(p)
        yield ('ink','gold','red')[i%3],block(-.6,.6,-4,-.22,-.15,.15).apply_translation(p)
        yield 'shoe',block(-.64,.64,-4.8,-4,-.36,.36).apply_translation(p)


def members():
    yield 'court',block(-19,19,-.6,0,-38,62)
    yield from place(tower(),0,48)
    for z in ROWS:
        yield from place(gate(),0,z)
    yield from moving()
