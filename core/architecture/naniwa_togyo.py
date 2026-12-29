"""Naniwa Togyo — imagined Osaka shrine flotilla. Y up, metres.
Moored at equal trim; towing and gangway purchase external.
"""
import numpy as np
from .chichibu import roundwood
from .garan import place
from .kigumi import block, mitesaki, sori
from .matsue_funa import apron
from .woolhall import cut_stock


PITCH = 23.97


def frame():
    """Deep floor with reduced tongues through both futtocks; drop vertical tusks."""
    def taper(m):
        x,y,_ = m.vertices.T
        edge = np.isclose(abs(x),4.32)
        x[edge] += np.sign(x[edge])*.13*(y[edge]-.3)
        return m
    floor = cut_stock([-4.53,-4.32,-4.1,-3.6,3.6,4.1,4.32,4.53],
                      [0,.1,.5,.6],[-.3,-.18,-.1,.1,.18,.3],
                      lambda i,j,k:i==3 or (j==1 and 1<=k<=3 and not (k==2 and i in (1,5))))
    yield 'floor',taper(floor)
    for s in (-1,1):
        yield 'futtock',cut_stock(sorted([s*3.6,s*4.1]),[0,.1,.5,2.48],
                                  [-.35,-.18,.18,.35],lambda i,j,k:j!=1 or k!=1)
        yield 'tusk',taper(block(*sorted([s*4.1,s*4.32]),.01,.81,-.1,.1))


def barge():
    for z in range(-8,9):
        yield from place(frame(),0,z)
        yield 'deckbeam',block(-4.6,4.6,2.48,2.8,z-.18,z+.18)
    for j in range(72):
        z = j/4-9
        yield 'hinoki',block(-4.8,4.8,2.8,3,z,z+.25)
    for i in range(24):
        x = i*.4-4.8
        yield 'bottom',block(x,x+.4,-.28,0,-9,9)
    for s in (-1,1):
        yield 'bulkhead',block(-4.6,4.6,0,2.8,*sorted([s*8.7,s*9]))
        for j in range(10):
            yield 'strake',block(*sorted([s*4.6,s*4.8]),j*.28,(j+1)*.28,-9,9)
        for h in (.9,1.9):
            yield 'wale',block(*sorted([4.1*s,4.6*s]),h,h+.26,-8.7,8.7)
        x = s*4.5
        for z in np.linspace(-8.75,8.75,51):
            yield 'baluster',block(x-.06,x+.06,3,4,z-.06,z+.06)
        yield 'rail',block(x-.1,x+.1,4,4.15,-9,9)
        for z in (-7,7):
            yield 'standard',roundwood(.1,6,x,4.15,z)
            yield 'silk',block(x-.03,x+.03,6,10,*sorted([z,z-1.3*np.sign(z)]))


def shrine(tiers):
    for level in range(tiers):
        a = 3.6-.65*level
        y = 3+5*level
        for s in (-1,1):
            z = s*a
            for x in (-a,0,a):
                yield 'hashira',block(x-.2,x+.2,y,y+3.8,z-.2,z+.2)
                yield from place(mitesaki(0,(y+3.8)*2,0,s),x,z,scale=.5)
            yield 'plate',block(-a-.5,a+.5,y+4.7,y+5,z-.2,z+.2)
            yield 'lintel',block(-a-.4,a+.4,y+3.52,y+3.8,z+s*.42-.1,z+s*.42+.1)
            for x in np.linspace(-a,a,13):
                yield 'chochin',roundwood(.21,.82,x,y+2.7,z+s*.42)
            for j in range(17):
                u = a*(j-8)/9
                yield 'koshi',block(s*a-.06,s*a+.06,y,y+3.8,u-.046,u+.046)
        for x in np.linspace(-a,a,13):
            yield 'joist',block(x-.1,x+.1,y+4.7,y+4.88,-a+.2,a-.2)
        yield 'ceiling',block(-a-.2,a+.2,y+4.88,y+5,-a+.2,a-.2)
        if level+1<tiers:
            yield from sori(a+1.85,a+1.85,2.25,1.05,y+4.58,6)
        else:
            yield from sori(a+1.85,a+1.85,a+1.7,3,y+4.58,12)
            yield 'sorin',roundwood(.22,3,0,y+7.58,0)
            for j in range(9):
                yield 'gold',roundwood(.85-.065*j,.1,0,y+7.8+j*.29,0,.22)


def bridge():
    for role,m in apron():
        if role=='bollard':
            m.vertices[:,2] = np.minimum(m.vertices[:,2],.5)
        yield role,m.apply_translation([0,2.84,-9.5])


def members():
    yield 'river',block(-33,33,-2,.68,-41,41)
    for x in (-18,0,18):
        for row in (-1,0,1):
            z = row*PITCH
            yield from place(barge(),x,z)
            yield from place(shrine(2+(x==row==0)),x,z)
            if row!=-1:
                yield from place(bridge(),x,z)
