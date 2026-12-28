"""Suwa festival raising sequence. Conjectural trunnion shoes, metres Y up."""
from math import pi, sin, cos
import numpy as np
from trimesh.transformations import rotation_matrix
from .ayutthaya import AXIS
from .chichibu import roundwood
from .hida import timber
from .kigumi import block
from .suwa import rope, ring


def eye(x,width,low,high):
    m = roundwood(1,width,0,x,0,.26).apply_transform(AXIS)
    yz = m.vertices[:,1:]
    r = abs(yz).max(1)
    outside = r>.5
    yz[outside] *= .85/r[outside,None]
    y = yz[:,0]
    y[np.isclose(y,-.85)] = low
    y[np.isclose(y,.85)] = high
    return m


def heel(a):
    """Angle from vertical; pivot stands two metres over grade."""
    if not 0<=a<=pi/2:
        raise ValueError('outside raising arc')
    for x in (-1.42,.92):
        yield 'cheek',eye(x,.5,-1.6,.85)
    yield 'axle',roundwood(.25,3.14,0,-1.42,0).apply_transform(AXIS)
    yield 'head',roundwood(.43,.17,0,-1.59,0).apply_transform(AXIS)
    rot = rotation_matrix(a,[1,0,0])
    yield 'shoe',eye(-.9,1.8,-.85,1.2).apply_transform(rot)
    yield 'socket',roundwood(.89,1.7,0,1.2,0,.78).apply_transform(rot)
    yield 'fir',roundwood(.78,21,0,1.2,0).apply_transform(rot)


def rig(a):
    yield from heel(a)
    yield 'sill',block(-2,2,-2,-1.6,-1.2,1.2)
    rot = rotation_matrix(a,[1,0,0])
    for y in (3.5,17.63,21):
        for k in range(5):
            yield 'binding',ring(.87,.09,y+.18*k,0,True).apply_transform(rot)
    for s in (-1,1):
        yield 'leg',timber((5*s,-2,-4),(1.4*s,26,-4),.34)
        yield 'stay',rope((1.5*s,25,-4),(6*s,-2,6),.085)
        yield 'stay',rope((1.5*s,25,-4),(6*s,-2,-11),.085)
        head = (.87*s,25,-4)
        yield 'fall',rope((.87*s,18*cos(a),18*sin(a)),head,.075)
        yield 'haul',rope(head,(.87*s,-.5,-9),.075)
        yield 'trestle',block(1.6*s-.2,1.6*s+.2,-2,0,-9.45,-8.55)
    yield 'drum',roundwood(.5,4,0,-2,0).apply_transform(AXIS).apply_translation([0,-.5,-9])
    yield 'beam',block(-2.4,2.4,24.7,25.3,-4.3,-3.7)
    for j in range(7):
        y = 1+3.4*j
        w = 5-3.6*(y+2)/28
        yield 'tie',block(-w-.5,w+.5,y,y+.25,-4.2,-3.8)


def canopy(w,d,h,rise):
    def pitch(x,z):
        t = 1-abs(z)/d
        return h+rise*(.35*t+.65*t*t)+1.6*(x/w)**8*(1-t)**2
    for s in (-1,1):
        for j in range(16):
            a,b = sorted((s*d*j/16,s*d*(j+1)/16))
            for i in range(160):
                x = w*(i/80-1)
                m = block(x,x+w/80,0,.16,a,b)
                u,y,z = m.vertices.T
                y += pitch(u,z)
                yield 'kawara',m
                if not i%2:
                    yield 'rafter',timber((x,pitch(x,a)-.1,a),(x,pitch(x,b)-.1,b),.095)
    yield 'ridge',block(-w-.6,w+.6,h+rise+.16,h+rise+.72,-.36,.36)


def tribune():
    for i in range(-8,9):
        x = 4*i
        for z,h in [(-7,10),(7,10),(-4,16),(4,16)]:
            yield 'post',block(x-.26,x+.26,0,h-1.2,z-.26,z+.26)
            for j in range(6):
                w,d = .42+.23*j,.24
                if j%2:
                    w,d = d,w
                yield 'arm',block(x-w,x+w,h-1.2+.2*j,h-1+.2*j,z-d,z+d)
            yield 'brace',timber((x,h-3,z),(x,h,z-np.sign(z)*2),.14)
        for y in (2,6,10,16):
            d = 8 if y<16 else 5
            yield 'tie',block(x-.16,x+.16,y,y+.34,-d,d)
        yield "stringer",timber((x,2.21,7),(x,8.69,-7.4),.15)
        if i==8:
            continue
        for j in range(24):
            z = 7-.6*j
            y = 2.34+.27*j
            yield 'seat',block(x,x+4,y,y+.14,z-.6,z)
            yield 'riser',block(x,x+4,y-.27,y,z-.09,z)
        for j in range(12):
            u = x+(j+.5)/3
            yield 'renji',block(u-.05,u+.05,10.34,16,-4.1,-4)
    for z,h in [(-7,10),(7,10),(-4,16),(4,16),(0,19.4)]:
        yield 'plate',block(-34,34,h,h+.44,z-.21,z+.21)
    for x in range(-32,33,4):
        yield 'king',block(x-.2,x+.2,16.34,19.4,-.2,.2)
    yield from canopy(36,10,9.9,4.7)
    yield from canopy(35,7,15.3,4.8)


def members():
    yield 'court',block(-38,38,-.4,0,-33,25)
    for x,a in zip((-24,-8,8,24),(1.48,1,.53,.04)):
        for role,m in rig(a):
            yield role,m.apply_translation([x,2,0])
    for role,m in tribune():
        yield role,m.apply_translation([0,0,-22])
