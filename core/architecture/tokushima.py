"""Awa Odori river theatre. Interpretive fan galleries with knock-down benches, Y up."""
from math import cos, sin, tan, pi
import numpy as np
from trimesh.transformations import rotation_matrix
from .ayutthaya import AXIS, bored
from .chichibu import roundwood, spin
from .hida import timber
from .kigumi import block

HALF = .09


def scissors(angle=.68):
    """Remove the loose seat before closing. Feet and heads rest on opposite arrises."""
    if not 0 <= angle <= .68:
        raise ValueError('outside folding stroke')
    h = .29*cos(angle)+.04*sin(angle)
    for s in (-1,1):
        m = bored(-.12,.24).apply_scale(.25)
        z = m.vertices[:,2]
        z[np.isclose(abs(z),.04)] *= .29/.04
        m.apply_transform(rotation_matrix(pi/2+s*angle,[1,0,0]))
        yield 'leg' if s<0 else 'leaf',m.apply_translation([s*.031,h,0])
    pin = roundwood(.0155,.16,0,-.08,0).apply_transform(AXIS)
    yield 'axle',pin.apply_translation([0,h,0])


def wedge(r,t,y,h,a=-1,b=1):
    m = block(a,b,y,y+h,r,t)
    m.vertices[:,0] *= tan(HALF)*m.vertices[:,2]
    return m


def roof(r,u):
    return 10.6-2.7*((r-20)/8)**2 + .85*u**4


def bay(i):
    aisle = abs(i) in (2,5)
    yield 'walk',wedge(11.6,14,1.82,.18)
    for side in (-1,1):
        x = side*.85
        yield 'pile',block(x-.12,x+.12,-1,1.82,11.8,12.04)
    if aisle:
        # Trim inner end to the straight edge of the dance runway in world space.
        a = i*2*HALF
        for role,y,h,w in [('bridge',.8,.2,.75),('keel',.5,.3,.16)]:
            m = block(-w,w,y,y+h,4,9.6)
            x,_,z = m.vertices.T
            start = z<5
            z[start] = (4+x[start]*sin(a))/cos(a)
            yield role,m
        for n in range(5):
            r = 9.6+.4*n
            yield 'step',wedge(r,r+.4,1+.2*n,.2)
            yield 'pile',block(-.12,.12,-1,1+.2*n,r+.08,r+.32)
    for j in range(10):
        r,y = 14+1.2*j,2+.52*j
        for k in range(6):
            z = r+.2*k
            yield 'tread' if aisle else 'board',wedge(z,z+.2,y-.12,.12)
        yield 'sill',wedge(r+.48,r+.72,y-.4,.28)
        for s in (-1,1):
            x = s*.68*tan(HALF)*(r+.6)
            yield 'pile',block(x-.12,x+.12,-1,y-.4,r+.48,r+.72)
            if not aisle:
                for role,m in scissors():
                    yield role,m.apply_translation([x,y,r+.7])
        if aisle:
            yield 'step',wedge(r+.6,r+1.2,y,.26)
        else:
            h = y+2*(.29*cos(.68)+.04*sin(.68))
            yield 'seat',wedge(r+.45,r+.95,h,.075,-.91,.91)
        if j:
            for s in (-1,1):
                yield 'brace',timber((s*.68*tan(HALF)*(r-.6),.2,r-.6),
                                     (s*.68*tan(HALF)*(r+.6),y-.68,r+.6),.06)
    for r in (13.4,26.6):
        for s in (-1,1):
            x = s*.78*r*tan(HALF)
            top = roof(r,.78)-.17
            yield 'post',block(x-.16,x+.16,-1,top-.6,r-.16,r+.16)
            for k in range(3):
                w = .24+.11*k
                yield 'arm',block(x-w,x+w,top-.6+.2*k,top-.4+.2*k,r-.17,r+.17)
        yield 'hanger',wedge(r-.09,r+.09,8.2,.15,-.78,.78)
        for k in range(5):
            x = (k-2)*.32*r*tan(HALF)
            yield 'cord',block(x-.015,x+.015,7.7,8.2,r-.015,r+.015)
            yield 'lantern' if k%2 else 'paper',roundwood(.175,.48,x,7.25,r)
    for k in range(12):
        a,b = k/6-1,(k+1)/6-1
        for j in range(20):
            r = 12+.8*j
            for role,l,h in [('rib',-.18,.18),('kawara',0,.085)]:
                m = wedge(r,r+.8,l,h,a,b if l==0 else a+.038)
                x,y,z = m.vertices.T
                y += roof(z,x/z/tan(HALF))
                yield role,m
    yield 'ridge',wedge(19.85,20.15,10.63,.32)


def members():
    yield 'river',block(-36,36,-1.3,-1,-32,32)
    for z in (-3,3):
        yield 'stringer',block(-28.6,28.6,.4,.7,z-.15,z+.15)
    for k in range(-110,110):
        yield 'stage',block(.26*k,.26*(k+1),.7,1,-4,4)
        if k%10==0:
            for z in (-3,3):
                yield 'pile',block(.26*k,.26*k+.3,-1,.4,z-.15,z+.15)
    for i in range(-6,7):
        for role,m in bay(i):
            for side in (0,pi):
                yield role,m.copy().apply_transform(spin(side+2*HALF*i))
