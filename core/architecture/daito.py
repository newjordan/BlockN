"""Konpon Daitō study: sixteen mandala columns inside a square five-bay aisle."""
from math import pi, tan, cos, sin
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block, solid, mitesaki, _U, _V, _W
from .kyozo import turn, seated_roof
from .yumedono import drum


def bracket(reach):
    """Radial arm opens upward; the mitred hoop drops over its uncut web."""
    arm = extrude_profile([(5.9,0),(reach,0),(reach,.6),(7.8,.6),(7.8,.3),
                           (7.2,.3),(7.2,.6),(5.9,.6)],.54)
    arm.vertices[:] = arm.vertices[:,[2,1,0]]*[1,1,-1]
    yield 'spoke',arm
    ring = extrude_profile([(-1,0),(-.27,0),(-.27,.3),(.27,.3),(.27,0),
                            (1,0),(1,.6),(-1,.6)],.6)
    ring.apply_translation([0,0,-7.5])
    x,_,z = ring.vertices.T
    ends = abs(x)>.9
    x[ends] *= -z[ends]*tan(pi/16)
    yield 'hoop',ring


def bay(i):
    angle = (i+.5)*pi/8
    reach = 10/max(abs(cos(angle)),abs(sin(angle)))
    yield 'foot',drum(.6,1,1.36).apply_translation([0,0,-7.5])
    yield 'mandala',drum(.46,1.36,15).apply_translation([0,0,-7.5])
    for y in (1.36,3,8,14.8):
        yield 'gilt',drum(.49,y,y+.13).apply_translation([0,0,-7.5])
    for y,end in ((15,8.36),(24,reach+.25)):
        yield 'daito',block(-.62,.62,y,y+.4,-8.1,-6.9)
        for role,m in bracket(end):
            yield role,m.apply_translation([0,y+.4,0])
    yield 'pillar',block(-.34,.34,16,24,-7.84,-7.16)
    for j in range(8):
        u = ((j+_U)/4-1)*tan(pi/16)
        for a,b,r,s in ((13,14.5,8.65,8.6),(14.5,16,8.6,8.55),(16,17,8.55,8.15),
                        (17,18,8.15,6.72),(18,24.4,6.72,6.72)):
            d = r+(s-r)*_V-.18*_W
            yield 'plaster' if a<18 else 'lacquer',solid(np.column_stack((u*d,a+(b-a)*_V,-d)))
    for y in (18,19,23):
        d = 7.16-.44*_W
        yield 'belt',solid(np.column_stack(((2*_U-1)*tan(pi/16)*d,y+.18*_V,-d)))
    # Polygonal balcony with a continuous outer guard.
    for y,h,r in ((16,.24,8.55),(16.5,.1,8.91),(17.35,.14,8.91)):
        d = 9.1-(9.1-r)*_W
        yield 'rail',solid(np.column_stack(((2*_U-1)*tan(pi/16)*d,y+h*_V,-d)))
    for j in range(-4,5):
        x = j*.39
        yield 'baluster',block(x-.055,x+.055,16.24,17.35,-9.06,-8.94)


def facade():
    for i in range(6):
        x = (i-2.5)*4.8
        yield 'hashira',block(x-.35,x+.35,1,9,-12.35,-11.65)
        yield from mitesaki(x,9,-12,-1)
    for x in (-9.6,-4.8,4.8,9.6):
        yield 'panel',block(x-2.05,x+2.05,1,8,-12.1,-11.9)
        for j in range(-9,10):
            c = x+j*.21
            yield 'renji',block(c-.045,c+.045,4,7.6,-12.25,-12.1)
        for y in (1,3.8,7.6):
            yield 'nuki',block(x-2.05,x+2.05,y,y+.2,-12.32,-12.1)
    yield 'lintel',block(-11.65,11.65,8,9,-12.32,-11.68)
    for i in range(5):
        yield 'tread',block(-2.5,2.5,0,1-i*.2,-14.4-i*.4,-14-i*.4)
    for r,y in ((12,10.8),(13.8,10.8),(10,25)):
        yield 'plate',block(-r,r,y,y+.32,-r-.2,-r+.2)


def members():
    yield 'ishi',block(-14,14,0,.8,-14,14)
    for i in range(100):
        yield 'board',block(-14,14,.8,1,-14+i*.28,-13.72+i*.28)
    for i in range(4):
        yield from turn(facade(),i*pi/2)
    for i in range(16):
        yield from turn(bay(i),pi*(i+.5)/8)
    yield from seated_roof(16,7.4,3.9,11.1,26,(12,13.8),11.12)
    yield from seated_roof(14,13.3,9,25,36,(10,),25.32)
    for i in range(6):
        yield 'altar',drum(3.4-i*.32,1+i*.29,1.29+i*.29)
    yield 'shinbashira',drum(.65,2.74,16)
    yield 'shinbashira',drum(.65,16,34.2)
    yield 'crown',drum(1.1,34.16,35)
    yield 'spire',drum(.19,35,46)
    for i in range(9):
        y = 36+i*.95
        yield 'gilt',drum(2-i*.15,y,y+.24)
    yield 'jewel',trimesh.creation.icosphere(2,.73).apply_translation([0,46.73,0])
