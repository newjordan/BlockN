"""Nijō study: four alternating shoin linked by undulating nightingale walks.
The loose iron tongue bears against a nail; contact geometry, not sound synthesis.
"""
import numpy as np
from . import shoin, honmaru
from .garan import place
from .kigumi import block, wedged_bent


def station():
    """250 mm pitch. Hardwood peg through both batten and stringer.
    Local X runs outward. The folded tongue leaves the nail free in Z.
    """
    for role,a,b,d in [('stringer',1.4,1.6,.125), ('batten',1.32,1.4,.085)]:
        for lo,hi in [(.52,.63),(.67,.78)]:
            yield role,block(a,b,lo,hi,-d,d)
        for lo,hi in [(-d,-.02),(.02,d)]:
            yield role,block(a,b,.63,.67,lo,hi)
    yield 'peg',block(1.29,1.63,.63,.67,-.02,.02)
    yield 'back',block(1.30,1.32,.55,.615,-.08,.08)
    for a,b in [(-.08,-.01),(.01,.08)]:
        yield 'tongue',block(1.12,1.30,.55,.565,a,b)
    yield 'nail',block(1.17,1.19,.525,.78,-.01,.01)


def walk():
    for i in range(64):
        z = i/4-7.875
        yield 'plank',block(-3,3,.78,.9,z-.125,z+.125)
        for turn in (0,2):
            yield from place(station(),0,z,turn)
    for z in range(-7,8,2):
        for x in (-2.6,-1.5,1.5,2.6):
            yield 'ishi',block(x-.32,x+.32,0,.25,z-.32,z+.32)
        yield 'bearer',block(-3,3,.25,.52,z-.16,z+.16)
        yield from wedged_bent(2.6,z,.9,4.8)
    for s in (-1,1):
        x = 2.6*s
        yield 'rim',block(x-.12,x+.12,.52,.78,-8,8)
        yield 'plate',block(x-.2,x+.2,4.8,5,-8,8)
        for z in range(-7,7,2):
            for y in (1.05,1.86,3.6):
                yield 'rail',block(x-.08,x+.08,y,y+.11,z+.2,z+1.8)
            for j in range(1,8):
                u = z+.2+j*.2
                yield 'pale',block(x-.04,x+.04,1.16,1.86,u-.04,u+.04)
    # Sawn ribs with tangent reversal near the eaves; common springing on plates.
    for i in range(-20,20):
        def strip(a,b,y,h):
            m = block(i/5,(i+1)/5,y,y+h,a,b)
            x = np.abs(m.vertices[:,0])
            x = np.where(abs(x-2.6)<.21,2.6,x)
            m.vertices[:,1] += 5+.75*(np.cos(x*np.pi/4)-np.cos(2.6*np.pi/4))/2
            return m
        for z in range(-7,8,2):
            yield 'rib',strip(z-.11,z+.11,0,.22)
        for j in range(-16,16):
            yield 'copper',strip(j/2,(j+1)/2,.22,.1)
        for z in (-8,7.86):
            yield 'gilt',strip(z,z+.14,-.12,.34)


def members():
    for i,x in enumerate((-7,7,-7,7)):
        z = 32*i
        if i==3:
            yield from place(honmaru.audience(),x,z+2)
        else:
            yield from place(shoin.hall(1,5+i*.7),x,z)
            yield from place(walk(),0,z+16)
    for i in range(6):
        yield 'tread',block(-9,-5,0,.15*(i+1),-10.4+i*.4,-10+i*.4)
