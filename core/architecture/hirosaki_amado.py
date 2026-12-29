"""Hirosaki Amado — conjectural snow keep and lifting shutter enceinte. Y up, m."""
import numpy as np
from . import tenshukaku
from .kigumi import block, sori, tokyo
from .mino import sleeve
from .woolhall import cut_stock

SITES = list(range(-36,37,4))
Z = -32
H = 5.6


def hanger():
    # Tusk keys seat against the outer cheeks. Taper only the bore's outer wall.
    xs = [-.8,-.68,-.54,.54,.68,.8]
    axle = cut_stock(xs,[-.12,-.055,.055,.12],[-.12,.12],lambda i,j,k:not(i%2 and j==1))
    def taper(m):
        x,y,z = m.vertices.T
        mask = np.isclose(abs(x),.68)
        x[mask] += np.sign(x[mask])*z[mask]*.15
        return m
    yield 'spindle',taper(axle)
    for s in (-1,1):
        cheek = cut_stock([-.12,.12],[-.3,-.12,.12,.8],[-.2,-.12,.12,.2],
                          lambda i,j,k:not(j==k==1))
        yield 'drop',cheek.apply_translation([.42*s,0,0])
        yield 'tusk',taper(cut_stock([.61*s-.07,.61*s+.07],[-.055,.055],
                                     [-.36,-.12,.12,.36],lambda *a:True))
    yield 'bush',sleeve(.6,.12,.2,True)


def moving():
    yield 'sheave',sleeve(.16,.204,.48)
    for s in (-1,1):
        yield 'flange',sleeve(.06,.204,.55).apply_translation([s*.11,0,0])
        yield 'mark',block(-.035,.035,.22,.52,-.01,.01).apply_translation([s*.15,0,0])
    for i in range(12):
        yield 'shutter',block(-1.8,1.8,-5.5+.2*i,-5.3+.2*i,-.56,-.44)
    for x in (-1.48,0,1.48):
        yield 'strap',block(x-.07,x+.07,-5.5,-3.1,-.61,-.56)
    yield 'weight',block(-.25,.25,-1.7,-.65,.32,.68)
    yield 'haul',block(-.02,.02,-3.1,0,-.52,-.48)
    yield 'fall',block(-.02,.02,-.65,0,.48,.52)


def motion():
    for x in SITES:
        for r,m in moving():
            yield r,m.apply_translation([x,H,Z])


def bay():
    yield from hanger()
    for i in range(24):
        m = block(-.02,.02,0,1,.48,.52)
        x,y,z = m.vertices.T
        a = (i+y)*np.pi/24
        y[:],z[:] = z*np.sin(a),z*np.cos(a)
        # (sin,cos) advances from the rear tangent over the crown.
        yield 'cord',m
    for s in (-1,1):
        for d in (-.67,-.33):
            yield 'track',block(s*1.79-.11,s*1.79+.11,-H,.8,d-.05,d+.05)
    for z in (0,5):
        yield 'post',block(1.82,2.18,-H,.8,z-.18,z+.18)
        yield from tokyo(2,1,z,1 if z else -1)
    yield 'binder',block(1.8,2.2,.8,1,.24,4.76)
    for i in range(8):
        x = -2+i*.5
        yield 'paper',block(x,x+.44,-5.2,-.4,4.92,5.04)
        yield 'renji',block(x+.44,x+.5,-5.2,-.4,4.92,5.04)
    for i in range(4):
        for j in range(3):
            x,z = -1.92+i*.96,1+j*1.2
            yield 'mat',block(x,x+.92,-H,-H+.06,z,z+1.16)
            yield 'border',block(x+.92,x+.96,-H,-H+.06,z,z+1.16)


def winter(stream):
    for r,m in stream:
        if r=='kawara':
            yield 'snow',m.copy().apply_translation([0,.16,0])
        yield r,m


def members():
    yield 'ice',block(-64,64,-2,-1,-56,48)
    yield 'bank',block(-40,40,-1,0,-34,26)
    for r,m in winter(tenshukaku.members()):
        yield r,m.apply_scale(1.56)
    for x in SITES:
        for r,m in bay():
            yield r,m.apply_translation([x,H,Z])
    for z in (Z,Z+5):
        yield 'post',block(-38.18,-37.82,0,6.4,z-.18,z+.18)
        yield 'lintel',block(-38.2,38.2,6.4,6.6,z-.24,z+.24)
        yield 'keta',block(-38.2,38.2,7.24,7.5,z-.24,z+.24)
    for r,m in winter(sori(40,4.6,4.5,2.6,7.4,10)):
        yield r,m.apply_translation([0,0,Z+2.5])
    yield 'ridge',block(-36,36,10,10.54,Z+2.29,Z+2.71)
    yield from motion()
