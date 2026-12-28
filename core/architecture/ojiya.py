"""Ojiya snow-bleaching festival fantasy. Seven stepped weaving sheds, Y up, metres."""
from math import sin, cos
import numpy as np
import trimesh
from .akita import rod
from .garan import slope
from .kigumi import block, wedged_bent, tokyo


def bored(radius, depth):
    """Square elm stock around a polygonal through bore."""
    m = trimesh.creation.annulus(radius,.2,depth,sections=32)
    xy = m.vertices[:,:2]
    outer = np.linalg.norm(xy,axis=1)>.15
    xy[outer] *= .2/np.abs(xy[outer]).max(axis=1)[:,None]
    return m


def rocker(angle):
    yield 'peg',trimesh.creation.cylinder(.083,.92,sections=32)
    for s in (-1,1):
        yield 'cheek',bored(.084,.18).apply_translation([0,0,s*.24])
        yield 'stop',trimesh.creation.annulus(.084,.14,.09,sections=32).apply_translation([0,0,s*.39])
    turn = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    yield 'hub',bored(.09,.26).apply_transform(turn)
    for s in (-1,1):
        arm = block(*sorted((s*.2,s*.98)),-.14,.14,-.13,.13)
        yield 'arm',arm.apply_transform(turn)
        x,y = s*.9*cos(angle),s*.9*sin(angle)
        yield 'cord',rod((x,y,0),(x,y-1.6,0),.035)
        for h in (-1.7,-3.7):
            yield 'shaft',block(x-.08,x+.08,y+h,y+h+.1,-1.5,1.5)
        for side in (-1,1):
            z = side*1.44
            yield 'stile',block(x-.07,x+.07,y-3.6,y-1.7,z-.06,z+.06)


def loom(angle):
    for role,m in rocker(angle):
        yield role,m.apply_translation([0,5,0])
    for s in (-1,1):
        z = s*.24
        yield 'hanger',block(-.2,.2,5.2,5.8,z-.09,z+.09)
        x = s*3
        yield 'roller',rod((x,2.15,-1.8),(x,2.15,1.8),.2)
        for side in (-1,1):
            u = side*1.65
            yield 'stand',block(x-.19,x+.19,0,1.95,u-.13,u+.13)
            yield 'mast',block(s*1.8-.15,s*1.8+.15,0,5.8,u-.15,u+.15)
        yield 'lintel',block(s*1.8-.15,s*1.8+.15,5.8,6.1,-2,2)
        for i in range(12):
            z = (i-5.5)*.22+s*.055
            a,b = s*.9*cos(angle),s*.9*sin(angle)
            yield 'heddle',rod((a,1.4+b,z),(a,3.3+b,z),.017)
            for end in (-3,3):
                yield 'indigo' if s>0 else 'ramie',rod((end,2.35,z),(a,2.35+b,z),.026)
    yield 'lintel',block(-1.65,1.65,5.8,6.1,-.36,.36)


def shed(length,h):
    for z in range(-length,length+1,4):
        yield from wedged_bent(6,z,0,h)
        yield 'girder',block(-7,7,-.55,-.2,z-.22,z+.22)
        yield 'king',block(-.15,.15,h-.39,h+7.64,z-.15,z+.15)
        for s in (-1,1):
            x = s*6
            yield 'ishi',block(x-.65,x+.65,-2,-1.6,z-.65,z+.65)
            yield 'pier',block(x-.34,x+.34,-1.6,-.8,z-.34,z+.34)
            yield from tokyo(x,h,z,s)
            yield 'rafter',rod((0,h+7.64,z),(s*8,h-.36,z),.18)
            yield 'strut',rod((x,h-.39,z),(s*3,h+4.64,z),.15)
    for i in range(-length*4,length*4):
        yield 'board',block(-7,7,-.2,0,i/4,(i+1)/4)
    for s in (-1,1):
        x = s*6
        seat = block(x-.22,x+.22,h+.64,h+2,-length-1,length+1)
        v = seat.vertices
        top = v[:,1]>h+1
        v[top,1] = h+7.64-abs(v[top,0])-.18*2**.5
        yield 'keta',seat
        yield 'sill',block(x-.22,x+.22,-.8,-.55,-length,length)
        for i in range(16):
            a,b = sorted((s*i/2,s*(i+1)/2))
            for j in range(-2*length-4,2*length+4):
                yield slope('kawara' if i<15 else 'fascia',a,b,j/2,(j+1)/2,
                            lambda u,v:h+7.91-abs(u),.19)
        for i in range(1,12):
            u = i*.48
            for side in (-1,1):
                yield 'renji',block(side*u-.06,side*u+.06,h,h+7.65-u,s*length-.07,s*length+.07)
        for z in range(-length,length,4):
            if abs(z+2)>4:
                yield 'paper',block(x-.04,x+.04,.4,h-1,z+.2,z+3.8)
                for j in range(10):
                    yield 'lattice',block(x-.11,x+.11,0,h-1,z+.2+j*.37,z+.27+j*.37)
                for y in range(1,h-1,2):
                    yield 'rail',block(x-.14,x+.14,y,y+.12,z+.2,z+3.8)
    yield 'ridge',block(-.24,.24,h+8.1,h+8.55,-length-2.4,length+2.4)
    for i,z in enumerate(range(-length+4,length,8)):
        for role,m in loom(.36*(-1)**i):
            yield role,m.apply_translation([0,0,z])


def members():
    for i in range(-3,4):
        for role,m in shed(36-4*abs(i),18-3*abs(i)):
            yield role,m.apply_translation([20*i,0,0])
        if i<3:
            x = 20*i+10
            for j in range(-12,12):
                yield 'board',block(x-3,x+3,-.2,0,j/4,(j+1)/4)
            for z in (-2.9,2.9):
                yield 'girder',block(x-4,x+4,-.55,-.2,z-.1,z+.1)
                yield 'rail',block(x-3,x+3,1.1,1.25,z-.1,z+.1)
                for j in range(-10,11):
                    yield 'baluster',block(x+j*.28-.05,x+j*.28+.05,0,1.1,z-.05,z+.05)
