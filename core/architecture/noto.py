"""Noto-inspired salt terraces, rocking brine lifts and drying lofts. Y up, metres."""
from math import pi, sin, cos
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .garan import slope
from .kigumi import block
from .nishijin import line
from .woolhall import cut_stock


def fulcrum(angle):
    """Stationary square gudgeon captured by two oak keys; loose round lever eye."""
    if abs(angle) > .38:
        raise ValueError('outside lift stroke')
    for s in (-1,1):
        x = .46*s
        yield 'fork',cut_stock([x-.14,x+.14],[-3.4,-.1,.1,.44],[-.26,-.1,.1,.26],
                               lambda i,j,k: j!=1 or k!=1)
    yield 'shaft',cut_stock([-.84,-.68,-.6,.6,.68,.84],[-.1,.1],[-.1,-.05,.05,.1],
                            lambda i,j,k: not (i in (1,3) and k==1))
    for x in (-.64,.64):
        yield 'key',block(x-.04,x+.04,-.29,.29,-.05,.05)
    eye = trimesh.creation.annulus(.145,.36,height=.56,sections=32)
    eye.apply_transform(rotation_matrix(pi/2,[0,1,0]))
    # Map outer loop to long rectangular stock without disturbing the bore.
    x,y,z = eye.vertices.T
    mask = np.hypot(y,z)>.3
    scale = np.maximum(abs(y),abs(z))[mask]
    y[mask] *= .28/scale
    z[mask] *= np.where(z[mask]<0,4.6,2.7)/scale
    yield 'lever',eye.apply_transform(rotation_matrix(angle,[1,0,0]))


def lift(angle):
    yield from fulcrum(angle)
    for s in (-1,1):
        yield 'brace',line([s*.46,-1,0],[s*1.5,-3.4,0],.15)
    turn = rotation_matrix(angle,[1,0,0])
    yield 'weight',block(-.49,.49,-.92,-.28,1.65,2.65).apply_transform(turn)
    z,h = -4.25*cos(angle),4.25*sin(angle)
    yield 'rope',rod([0,h,z],[0,h-1.1,z],.028)
    for s in (-1,1):
        yield 'bail',line([0,h-1.1,z],[s*.39,h-1.52,z],.038)
    tub = trimesh.creation.annulus(.35,.41,height=.54,sections=24)
    tub.apply_transform(rotation_matrix(pi/2,[1,0,0]))
    yield 'tub',tub.apply_translation([0,h-1.79,z])
    yield 'base',rod([0,h-2.06,z],[0,h-2.00,z],.35)


def terrace(row):
    yield 'earth',block(-41,41,-2-3*row,-.48,-12,12)
    yield 'walk',block(-40,40,-.48,0,-1,12)
    for i in range(10):
        x = i*8-36
        for role,m in lift(.35*sin(i*1.5+row)):
            yield role,m.apply_translation([x,3.4,0])
        for z in (-8.5,-3.5):
            for j in range(32):
                a = x-4+j*.25
                yield 'board',block(a,a+.248,-.48,-.35,z-2.5,z+2.5)
            yield 'brine',block(x-3.9,x+3.9,-.35,-.17,z-2.4,z+2.4)
            for s in (-1,1):
                a,b = x+s*3.95,z+s*2.45
                yield 'rim',block(a-.05,a+.05,-.35,.12,z-2.5,z+2.5)
                yield 'rim',block(x-3.9,x+3.9,-.35,.12,b-.05,b+.05)
    # Raised slatted racks beneath a continuous swept ridge.
    for x in range(-38,39,4):
        for z in (4,10):
            yield 'pad',block(x-.5,x+.5,0,.4,z-.5,z+.5)
            yield 'pillar',block(x-.24,x+.24,.4,7,z-.24,z+.24)
            for s in (-1,1):
                yield 'brace',line([x,5,z],[x+s*1.8,6.55,z],.18)
        yield 'tie',block(x-.2,x+.2,7,7.36,3,11)
        yield 'king',block(x-.15,x+.15,7.36,10.05,6.85,7.15)
    for z in (4,10):
        yield "purlin",block(-40,40,7.36,7.77,z-.16,z+.16)
        for h in (2.45,6.55):
            yield 'nuki',block(-40,40,h,h+.35,z-.17,z+.17)
    for i in range(320):
        x = -40+i*.25
        yield 'board',block(x,x+.24,2.8,3,3.5,10.5)
        for z in (5,9):
            for h in (3.8,4.6):
                yield 'salt',block(x,x+.22,h,h+.08,z-.6,z+.6)
    for z in (5,9):
        for h in (3.65,4.45):
            yield 'rail',block(-40,40,h,h+.15,z-.1,z+.1)
        for x in range(-39,40,3):
            yield 'leg',block(x-.08,x+.08,3,4.45,z-.08,z+.08)
    def roof(x,z):
        return 10.05-.94*abs(z-7)+.06*(z-7)**2
    for s in (-1,1):
        for j in range(12):
            a,b = sorted((7+s*j*.4,7+s*(j+1)*.4))
            for i in range(160):
                x = -40+i*.5
                yield slope('kawara',x,x+.495,a,b,lambda u,v:roof(u,v)+.2,.1)
                if i%4==0:
                    yield slope('spar',x,x+.16,a,b,roof,.2)
    yield 'ridge',block(-40,40,10.35,10.7,6.8,7.2)
    for i in range(18):
        yield 'tread',block(38.5,40,0,(i+1)/6,-2.5+i/3,-2.5+(i+1)/3)


def members():
    for row in range(3):
        for role,m in terrace(row):
            yield role,m.apply_translation([0,row*3,24*(row-1)])
