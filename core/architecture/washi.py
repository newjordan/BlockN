"""Three falls of a mountain paper works. Y up, cam axes along Z, metres."""
from math import asin, atan2, cos, hypot, pi, sin
import trimesh
from . import kondo, suisya
from .kigumi import block
from .uto import bored


def bearing():
    # Square journal box trapped between cheeks by a long transverse key.
    box = bored(-.07,.07,-.07,.07,-.22,.22,0)
    box.vertices[:,:2] *= 7.5
    yield 'journal',box.apply_translation([0,4.5,0])
    yield 'pedestal',block(-.525,.525,0,3.975,-.22,.22)
    for s in (-1,1):
        cheek = bored(-.11,.11,-2.5525,.16,-.1,.1,0)
        cheek.vertices[:] = cheek.vertices[:,[2,1,0]]*[1,2,-2]+[.625*s,5.105,0]
        yield 'cheekpost',cheek
    yield 'lockbar',block(-.9,.9,5.025,5.185,-.08,.08)


def lift(t):
    # The underside of the revolving tappet bears on the upper face of
    # the tail. Solve signed normal distance to the lever, then stop at pulp.
    x,y = .65*cos(t),4.5+.65*sin(t)
    dx,dy = 1.8-x,y-4
    return max(0,asin(.21/hypot(dx,dy))-atan2(dy,dx))


def hammer(t):
    angle = lift(t)
    x,y = .65*cos(t),4.5+.65*sin(t)
    yield 'tappet',suisya.shaft(x,y,-.28,.28,.09)
    for s in (-1,1):
        yield 'cam',suisya.radial(0,t,.28,.74,.21,s*.24-.04,s*.24+.04)
        yield 'fork',block(1.62,1.98,0,4.18,s*.27-.1,s*.27+.1)
    yield 'pivot',suisya.shaft(1.8,4,-.42,.42,.075)
    rot = trimesh.transformations.rotation_matrix(angle,[0,0,1],[1.8,4,0])
    yield 'helve',block(-1,4.8,3.88,4.12,-.14,.14).apply_transform(rot)
    yield 'pestle',block(4.36,4.8,2,3.88,-.16,.16).apply_transform(rot)
    yield 'anvil',block(3.94,5.22,0,1.88,-.5,.5)
    yield 'pulp',block(4.06,5.1,1.88,2,-.41,.41)


def battery(t):
    for role,m in suisya.wheel(t):
        if role not in ('pier','axle'):
            yield role,m
    yield 'axle',suisya.shaft(0,4.5,-13,5,.3)
    for z in (-12.7,-9,4.5):
        for role,m in bearing():
            yield role,m.apply_translation([0,0,z])
    for i in range(10):
        for role,m in hammer(t+i*pi/5):
            yield role,m.apply_translation([0,0,-7.75+1.25*i])


def drying():
    for role,m in kondo.members():
        if role not in ('altar','altarleg','dais'):
            yield role,m
    # Five drying aisles, staggered shelves of individual pasted sheets.
    for x in range(-8,9,4):
        for z in range(-8,9,4):
            for s in (-1,1):
                yield 'rack',block(x+s*1.44-.06,x+s*1.44+.06,1.2,6,z-.18,z+.18)
            for j in range(12):
                y = 1.5+.36*j
                yield 'ledge',block(x-1.38,x+1.38,y,y+.06,z-.16,z+.16)
                for k in range(4):
                    a = x-1.36+.69*k
                    yield 'tablet',block(a,a+.65,y+.06,y+.1,z-.6,z+.6)
                    yield 'sheet',block(a+.03,a+.62,y+.1,y+.11,z-.56,z+.56)


def members(phase=0.):
    yield 'bench',block(-28,-21,-2,30,-14,6)
    for i in range(3):
        x,h = 14*(i-1),20-10*i
        yield 'bench',block(x-7,x+7,-2,h,-14,6)
        for j in range(h+2):
            for k in range(7):
                a = x-7+2*k
                yield 'ishi',block(a,a+1.99,j-2,j-1.01,-14.32,-14)
        for role,m in battery(phase+i*pi/6):
            yield role,m.apply_translation([x,h,0])
        # Tailrace passes over the retaining edge into the next headrace.
        for j in range(28):
            a = x-13+j*.5
            yield 'flume',block(a,a+.5,h+10,h+10.12,-12,-10)
        for z in (-12,-10):
            yield 'bank',block(x-13,x+1,h+10.12,h+10.28,z-.08,z+.08)
        yield 'water',block(x-13,x+1,h+10.12,h+10.24,-11.92,-10.08)
        yield 'fall',block(x+1,x+1.22,h+8.14,h+10.24,-11.77,-10.23)
        for z in (-11.91,-10.09):
            yield 'runner',block(x-7,x+1,h+9.62,h+10,z-.09,z+.09)
        for a in (-6,-4.6,-2.5):
            for z in (-11.91,-10.09):
                yield 'strut',block(x+a-.1,x+a+.1,h,h+9.62,z-.09,z+.09)
    yield 'bench',block(-18,18,-2,10,6,36)
    for role,m in drying():
        yield role,m.apply_translation([0,10,22])
