"""Itsukushima-inspired tidal theatre. Invented surge-following linkage, Y up."""
from math import asin, pi, sqrt, sin
import numpy as np
import trimesh
from .hongu import sanctuary
from .kigumi import block, mitesaki, sori


def eye(width, direction):
    """Round bore in a square head with integral extended heel, axis X."""
    m = trimesh.creation.annulus(r_min=.155,r_max=.4,height=width,sections=48)
    v = m.vertices
    outside = np.linalg.norm(v[:,:2],axis=1)>.3
    p = v[outside,:2]
    p *= .4/np.abs(p).max(axis=1)[:,None]
    p[np.isclose(p[:,0],-.4*direction),0] *= 3
    # Relieve nose corners under the opposing deck; lower fixed cheeks
    # for the sloping planks at either extreme of travel.
    if width == .24:
        p[:,1] *= .8
    else:
        p[:,1] *= 1-.5*np.maximum(0,p[:,0]*direction)
    v[outside,:2] = p
    v[:] = v[:,[2,1,0]]*[1,1,-1]
    return m


def hinge(direction,tilt):
    turn = trimesh.transformations.rotation_matrix(tilt,[1,0,0])
    yield 'tongue',eye(.48,-direction).apply_transform(turn)
    for s in (-1,1):
        yield 'fork',eye(.24,direction).apply_translation([s*.38,0,0])
        yield 'button',block(s*.59-.07,s*.59+.07,-.24,.24,-.24,.24)
    pin = trimesh.creation.cylinder(radius=.15,height=1.04,sections=48)
    yield 'pintle',pin.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))


def reach(tide):
    if not -2 <= tide <= 2:
        raise ValueError('outside design tide')
    return sqrt(256-tide*tide)


def gangway(tide):
    run = reach(tide)
    angle = asin(tide/16)
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    for x in (-1.5,1.5):
        for d,h,z in [(1,0,0),(-1,tide,-run)]:
            for role,m in hinge(d,angle):
                yield role,m.apply_translation([x,h,z])
        yield 'stringer',block(x-.24,x+.24,-.4,.4,-14.8,-1.2).apply_transform(turn)
        for j in range(45):
            z = -1.4-.3*j
            yield 'baluster',block(x-.055,x+.055,.56,1.76,z-.055,z+.055).apply_transform(turn)
        yield 'rail',block(x-.1,x+.1,1.76,1.92,-15,-1).apply_transform(turn)
    for i in range(62):
        z = -.25*i-.25
        yield 'plank',block(-2,2,.4,.56,z-.25,z).apply_transform(turn)


def deck(w,length,floating=False):
    for j in range(length*4):
        z = .16+j/4
        yield 'board',block(-w,w,.4,.56,z,z+.25)
    for i in range(1,length,3):
        yield 'beam',block(-w,w,-.86,-.4,i+.4,i+.84)
        if not floating:
            for x in range(-w+1,w,4):
                yield 'pile',block(x-.32,x+.32,-7,-.86,i+.32,i+.92)
    for x in range(-w,w):
        inset = 0 if abs(x+.5) in (8.5,11.5) else .32
        yield 'joist',block(x+inset,x+1-inset,-.4,.4,1.2,length+.16)
        if floating:
            yield 'pontoon',block(x+.03,x+.97,-2.6,-.86,.7,length+.1)


def pine(x,y):
    if (x-4)**2+(y-4.8)**2<1.1:
        return 'sun'
    for a,b,w in [(-3,3,2.6),(2,3.7,2.1),(-1,5,2.5)]:
        if ((x-a)/w)**2+((y-b)/.78)**2<1+.14*sin(14*x):
            return 'needle'
        if 1<y<b and abs(x-a*(y-1)/(b-1))<.23:
            return 'trunk'
    return 'trunk' if abs(x-.34*sin(3*y))<.58-.07*y else 'gold'


def theatre():
    for role,m in deck(16,24,True):
        yield role,m.apply_transform(trimesh.transformations.rotation_matrix(pi,[0,1,0]))
    for x in (-8,8):
        for z in (-19,-5):
            yield 'hashira',block(x-.36,x+.36,.56,7,z-.36,z+.36)
            yield from mitesaki(x,7,z,1 if z==-5 else -1)
        yield 'tie',block(x-.32,x+.32,8.8,9.24,-21,-3)
    for z in (-20,-12,-4):
        yield 'summer',block(-10,10,9.24,9.72,z-.23,z+.23)
    for j in range(80):
        x = j*.175-7
        for k in range(36):
            y = .56+k*.18
            yield pine(x,y-.56),block(x,x+.175,y,y+.18,-5.15,-4.99)
    for y in (.56,3.6,6.8):
        yield 'backing',block(-8,8,y,y+.24,-4.99,-4.75)
    for role,m in sori(12,11,10.9,5,9.9,rows=14):
        yield role,m.apply_translation([0,0,-12])
    yield 'ridge',block(-1.6,1.6,14.9,15.36,-12.24,-11.76)


def gallery():
    yield from deck(4,60)
    for j in range(15):
        z = 2+4*j
        for x in (-3,3):
            yield 'hashira',block(x-.2,x+.2,.56,5,z-.2,z+.2)
            yield 'masu',block(x-.37,x+.37,5,5.36,z-.37,z+.37)
        yield 'tie',block(-4,4,5.36,5.7,z-.18,z+.18)
        yield 'king',block(-.14,.14,5.7,7.9,z-.14,z+.14)
    for x in (-3,3):
        yield 'rail',block(x-.11,x+.11,1.6,1.8,0,60)
    for role,m in sori(5,31,4.96,2.2,5.88):
        yield role,m.apply_translation([0,0,30])


def members(tide=1.6):
    run = reach(tide)
    yield from deck(46,30)
    for x in (-36,-20,0,20,36):
        for role,m in sanctuary(10 if not x else 8):
            yield role,m.apply_translation([x,.56,13])
    for s in (-1,1):
        for role,m in gallery():
            yield role,m.apply_translation([40*s,0,-60])
        for role,m in gangway(tide):
            yield role,m.apply_translation([10*s,0,0])
    for role,m in theatre():
        yield role,m.apply_translation([0,tide,-run])
