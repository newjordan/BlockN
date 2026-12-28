"""Ujigawa tea exchange. Interpretive stacked sieve works, metres Y up."""
from math import asin, cos, pi, sin
import numpy as np
from trimesh.transformations import rotation_matrix
from .ayutthaya import AXIS, bored
from .chichibu import roundwood
from .hida import timber
from .hita import link
from .kigumi import block
from .onbashira import canopy


def spindle(x,end,y,z,r):
    return roundwood(r,end-x,0,x,0).apply_transform(AXIS).apply_translation([0,y,z])


def drive(phase):
    """Scotch yoke: take horizontal throw only; allow for pendulum rise in slot."""
    z = .32*sin(phase)
    bottom = -2.4*cos(asin(z/2.4))
    yield 'shaft',spindle(-1.02,-.39,-3.35,0,.062)
    yield 'flywheel',spindle(-.39,-.17,-3.35,0,.48)
    yield 'roller',spindle(-.17,.17,-3.35+.32*cos(phase),z,.095)
    for s in (-1,1):
        u = z+s*.15
        yield 'guide',block(-.14,.14,bottom-1.42,bottom-.16,u-.055,u+.055)
    yield 'stop',block(-.14,.14,bottom-1.52,bottom-1.42,z-.205,z+.205)
    yield 'keel',block(-.16,.16,bottom-.16,bottom,z-1.42,z+1.42)
    m = bored(-.9,.32)
    y = m.vertices[:,1]
    y[np.isclose(y,-.16)] = -.85
    yield 'bearing',m.apply_translation([0,-3.35,0])


def sieve(phase):
    yield from drive(phase)
    a = asin(.32*sin(phase)/2.4)
    dy,dz = -2.4*cos(a),2.4*sin(a)
    for s in (-1,1):
        for z in (-1.3,1.3):
            x = s*1.36
            m = link(x-.08,.16,2.4)
            yield 'pendant',m.apply_transform(rotation_matrix(pi/2-a,[1,0,0])).apply_translation([0,0,z])
            for y,u in [(0,z),(dy,z+dz)]:
                yield 'pin',spindle(s*1.27-.23,s*1.27+.23,y,u,.062)
                m = bored(s*1.16-.1,.2)
                v = m.vertices[:,1]
                if not y:
                    v[np.isclose(v,.16)] = .45
                yield 'lug',m.apply_translation([0,y,u])
        yield 'rail',block(s*.99-.07,s*.99+.07,dy-.16,dy+.21,dz-1.56,dz+1.56)
        yield 'end',block(-.92,.92,dy-.16,dy+.21,dz+1.49*s-.07,dz+1.49*s+.07)
    for i in range(-23,23):
        yield 'warp',block(i*.04,i*.04+.024,dy,dy+.024,dz-1.42,dz+1.42)
    for i in range(-35,36):
        yield 'weft',block(-.92,.92,dy+.024,dy+.048,dz+i*.04-.012,dz+i*.04+.012)


def exchange(levels):
    h = 2+6*levels
    for x in range(-9,10,6):
        for z in (-6,0,6):
            yield 'pile',block(x-.29,x+.29,-1,h,z-.29,z+.29)
            for j in range(6):
                w,d = .42+.24*j,.24
                if j%2:
                    w,d = d,w
                yield 'arm',block(x-w,x+w,h+.2*j,h+.2*j+.2,z-d,z+d)
        yield 'tie',block(x-.21,x+.21,h+1.2,h+1.6,-8,8)
        yield 'king',block(x-.18,x+.18,h+1.6,h+6.8,-.18,.18)
        for s in (-1,1):
            yield 'brace',timber((x,h+1.6,s*6),(x,h+5.6,0),.15)
    yield 'plate',block(-11,11,h+6.8,h+7.2,-.21,.21)
    yield from canopy(11,8,h+1.2,6)
    for k in range(levels):
        y = 2+6*k
        for x in range(-9,10,6):
            yield 'joist',block(x-.19,x+.19,y-.65,y-.16,-8,8)
        for i in range(-40,40):
            yield 'board',block(-10,10,y-.16,y,i*.2,i*.2+.2)
        for z in (-6,0,6):
            yield 'nuki',block(-10,10,y+4.65,y+5.13,z-.19,z+.19)
        for x in (-6,0,6):
            for z in (-3,3):
                for offset in (-1.16,1.16):
                    u = x+offset
                    yield 'runner',block(u-.15,u+.15,y+4.65,y+5,z-2.81,z+2.81)
                for role,m in sieve(k+x*.3+z*.9):
                    yield role,m.apply_translation([x,y+4.2,z])
        for s in (-1,1):
            for i in range(-45,45):
                x = i*.2
                if abs(x)>2:
                    yield 'renji',block(x,x+.08,y,y+4.65,6*s-.06,6*s+.06)
            for i in range(-30,30):
                z = i*.2
                yield 'slat',block(9*s-.06,9*s+.06,y,y+4.65,z,z+.08)
            for lo,hi in ([(-10,10)] if s>0 else [(-10,-6.8),(-4.8,4.8),(6.8,10)]):
                yield 'railcap',block(lo,hi,y+1,y+1.14,7.8*s-.09,7.8*s+.09)
            for i in range(-10,11):
                if s<0 and abs(i) in (5,6):
                    continue
                yield 'baluster',block(i-.06,i+.06,y,y+1,7.8*s-.06,7.8*s+.06)
            for i in range(6):
                m = block(-10,10,0,.14,i*.36,i*.36+.36)
                m.vertices[:,1] += y+5.1-.48*m.vertices[:,2]
                m.vertices[:,2] = s*(6+m.vertices[:,2])
                if s<0:
                    m.invert()
                yield 'skirt',m


def members():
    yield 'river',block(-39,39,-1.4,-1,-13,18)
    for x in (-24,0,24):
        for role,m in exchange(2 if x else 5):
            yield role,m.apply_translation([x,0,0])
    for x in (-12,12):
        for k in range(2):
            y = 2+6*k
            for z in (-7,7):
                yield 'bridge',block(x-2,x+2,y-.28,y,z-1,z+1)
        # Rear return stair in the gap beside each wing.
        for i in range(30):
            y = 2+.2*i
            yield 'tread',block(x-.85,x+.85,y,y+.2,-6+i*.32,-5.68+i*.32)
        yield 'bridge',block(x-1,x+1,7.76,8,3.6,6)
        for u in (x-.7,x+.7):
            yield 'stringer',timber((u,1.8,-6),(u,7.8,3.6),.15)
            yield 'pile',block(u-.14,u+.14,-1,7.76,4.8,5.08)
    for k in range(4):
        y = 2+6*k
        sign = (-1)**k
        for j in range(30):
            x = sign*(j-14.5)*.32
            yield 'tread',block(x-.16,x+.16,y+.2*j,y+.2*j+.2,-11,-9)
        for z in (-10.85,-9.15):
            yield 'stringer',timber((-4.8*sign,y-.2,z),(4.8*sign,y+5.8,z),.15)
    for k in range(5):
        x = -5.8*(-1)**k
        y = 2+6*k
        yield 'landing',block(x-1,x+1,y-.24,y,-11,-8)
        if k<2:
            for u in (x-.85,x+.85):
                yield 'pile',block(u-.13,u+.13,-1,25.76 if not k else 19.76,-10.95,-10.69)
    for i in range(-85,85):
        yield 'quay',block(i*.4,i*.4+.4,1.74,2,8,13)
        if i%10==0:
            for z in (9,12):
                yield 'pile',block(i*.4-.2,i*.4+.2,-1,1.74,z-.2,z+.2)
