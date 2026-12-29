"""Kanmon night flotilla: six linked dance towers. Concept study, Y up, metres."""
from math import pi, sqrt, asin, cos, sin
import numpy as np
import trimesh
from .kigumi import block, wedged_bent, mitesaki, sori
from .oji_kitsune import lantern

SPAN = 13
SIGNS = (-1,1)


def linkage(rise):
    """Allow surge as well as heave: all six fixed-length links close."""
    if not abs(rise)<=3:
        raise ValueError('excess differential heave')
    return 26+sqrt(SPAN**2-rise**2), asin(rise/SPAN)


def yaw(a):
    return trimesh.transformations.rotation_matrix(-a,[0,1,0])


def hinge(angle):
    """Left bank. Two fixed lugs straddle one moving eye; shouldered oak pin."""
    def lug(side,depth):
        m = trimesh.creation.annulus(.184,.4,height=depth,sections=32)
        x,y,z = m.vertices.T
        tail = (side*x>.27)&(np.hypot(x,y)>.3)
        y[tail] *= sqrt(2)
        x[tail] = side
        return m
    for s in SIGNS:
        yield 'fork',lug(-1,.23).apply_translation([0,0,s*.315])
    yield 'eye',lug(1,.38).apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))
    yield 'journal',trimesh.creation.cylinder(.18,.88,sections=32)
    for s in SIGNS:
        yield 'stop',trimesh.creation.cylinder(.26,.08,sections=32).apply_translation([0,0,s*.48])


def gangway(angle):
    pitch = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    for z in (-2,2):
        for sign in SIGNS:
            for role,m in hinge(sign*angle):
                if sign<0:
                    m.apply_scale([-1,1,1]).apply_translation([SPAN*cos(angle),SPAN*sin(angle),0])
                yield role,m.apply_translation([0,0,z])
        yield 'girder',block(1,12,-.4,.4,z-.19,z+.19).apply_transform(pitch)
        for i in range(11):
            x = 1.5+i
            yield 'baluster',block(x-.08,x+.08,.58,1.62,z-.08,z+.08).apply_transform(pitch)
        yield 'rail',block(1,12,1.62,1.76,z-.12,z+.12).apply_transform(pitch)
    for x,y in ((0,0),(SPAN*cos(angle),SPAN*sin(angle))):
        left = -1 if not x else .22
        yield 'landing',block(x+left,x+left+.78,y+.4,y+.58,-2.5,2.5)
        yield 'lip',block(x-.5,x+.5,y+.58,y+.64,-2.5,2.5)
    for i in range(50):
        x = .25+i*.25
        yield 'tread',block(x,x+.25,.4,.58,-2.5,2.5).apply_transform(pitch)


def raft():
    # Hexagonal caisson: six walls, transverse floors and two plank skins.
    def plank(x,y,t,r):
        m = block(x,x+.25,y,y+t,-1,1)
        u,v,w = m.vertices.T
        w *= (2*r-abs(u))/sqrt(3)
        return m
    for i in range(-48,48):
        yield 'board',plank(i/4,.34,.24,12)
        yield 'keel',plank(i/4,-4,.32,12)
    for i in range(-11,12):
        yield 'rib',plank(i,-3.68,4.02,11.5)
    for i in range(6):
        for j in range(12):
            y = -3.68+.335*j
            m = block(11.5,12,y,y+.335,-1,1)
            m.vertices[:,2] *= m.vertices[:,0]/sqrt(3)
            yield 'strake',m.apply_transform(yaw(i*pi/3))


def tower(levels):
    yield from raft()
    for j in range(levels):
        r = 6-j
        h = .58+7*j
        for z in range(-r,r+1,2):
            yield from wedged_bent(r,z,h,h+4.6)
            for s in SIGNS:
                yield 'keta',block(s*r-.23,s*r+.23,h+4.6,h+5,z-.97,z+.97)
                yield from lantern(s*r,h+5,z,.36)
        for s in SIGNS:
            for x in range(-r,r+1,2):
                yield from mitesaki(x,h+4.6,s*r,s) if abs(x)<r else ()
                if abs(x)<r:
                    yield 'beam',block(x-.18,x+.18,h+4.31,h+4.6,*sorted((s*(r-.4),s*(r+.4))))
            yield 'purlin',block(-r,r,h+6.4,h+6.62,*sorted((s*(r+1.1),s*(r+1.4))))
            for k in range(-r*5,r*5):
                x = k/5
                if abs(x+.1)>2:
                    yield 'renji',block(x,x+.075,h,h+3.95,s*r-.32,s*r-.24)
        for x in range(-r+1,r,2):
            for z in range(-r,r+1,2):
                yield 'packing',block(x-.18,x+.18,h+4.31,h+4.6,z-.1,z+.1)
            yield 'sill',block(x-.18,x+.18,h+4.6,h+6.74,-r,r)
        for i in range(-4*r,4*r):
            yield 'board',block(i/4,i/4+.25,h+6.74,h+7,-r,r)
        yield from sori(r+3,r+3,3,1.35,h+5.65,rows=10)
        if j==levels-1:
            yield from sori(r,r,r-.35,4,h+7,rows=12)
            yield 'gold',block(-.35,.35,h+10.99,h+13,-.35,.35)
        else:
            for s in SIGNS:
                for k in range(-r,r):
                    yield 'rail',block(k,k+1,h+7.9,h+8.05,s*r-.08,s*r+.08)
                    yield 'baluster',block(k,k+.12,h+7,h+7.9,s*r-.08,s*r+.08)


def members(rise=2):
    distance,angle = linkage(rise)
    yield 'sea',block(-57,57,-6,-2.6,-57,57)
    for i in range(6):
        sign = (-1)**i
        origin = [-distance/2,-sign*rise/2,-distance*sqrt(3)/2]
        turn = yaw(i*pi/3)
        for role,m in tower(2+i%3):
            yield role,m.apply_translation(origin).apply_transform(turn)
        for role,m in gangway(sign*angle):
            yield role,m.apply_translation(np.add(origin,[13,0,0])).apply_transform(turn)
