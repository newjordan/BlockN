"""Season court and weight-driven clock pavilion. Y up; one turn = 48 beats."""
from math import cos, pi, sin
import trimesh
from . import kondo, washi
from .kigumi import block, mitesaki, sori, wedged_bent
from .suisya import radial, shaft


def train(beat):
    if not isinstance(beat,int) or not 0 <= beat <= 192:
        raise ValueError('four turns of cord available')
    angle = beat*pi/24
    yield 'arbor',shaft(0,4.5,-10.3,4.5,.3)
    for z in (-5,-2,4):
        for role,m in washi.bearing():
            yield role,m.apply_translation([0,0,z])
    for z in (0,2):
        yield 'drum',shaft(0,4.5,z-.58,z+.58,.8)
        for s in (-1,1):
            yield 'flange',shaft(0,4.5,z+s*.62-.04,z+s*.62+.04,.96)
        bottom = 1-.84*angle
        yield 'cord',block(-.88,-.8,bottom,4.5,z-.04,z+.04)
        for i in range(6):
            y = bottom-i*.27
            yield 'weight',block(-1.32,-.36,y-.27,y,z-.47,z+.47)
    # Face pins stop against alternate axial dogs half a pitch out of phase.
    yield 'wheel',shaft(0,4.5,-3.44,-3.2,3.25)
    for i in range(24):
        t = angle+i*pi/12
        pin = block(2.91,3.09,-.07,.07,-3.91,-3.44)
        pin.apply_transform(trimesh.transformations.rotation_matrix(t,[0,0,1]))
        yield 'pin',pin.apply_translation([0,4.5,0])
    for i,t in enumerate((pi/3,17*pi/24)):
        z = -3.55 if beat%2==i else -4.04
        dog = block(2.78,3.22,.07,.23,z-1.25,z)
        dog.apply_transform(trimesh.transformations.rotation_matrix(t,[0,0,1]))
        yield 'pallet',dog.apply_translation([0,4.5,0])
        x,y = 3*cos(t)-.15*sin(t),4.5+3*sin(t)+.15*cos(t)
        yield 'guide',block(x-.12,x+.12,y+.32,8.5,-4.58,-4.26)
        yield "bridge",block(x-.42,x+.42,y+.27,y+.32,-4.58,-4.26)
        for s in (-1,1):
            yield 'slide',radial(0,t,3+s*.27-.05,3+s*.27+.05,.56,-4.58,-4.26)
    # Twelve double hours, subdivided in quarters, with solar index.
    for x in (-2,2):
        yield "dialbrace",block(x-.14,x+.14,4.25,4.65,-10,-6.2)
    yield 'dial',shaft(0,4.5,-10.24,-10,3.86)
    for i in range(48):
        t = i*pi/24
        yield 'hour',radial(0,t,3 if i%4==0 else 3.55,3.8,.14,-10.35,-10.24)
    yield 'hand',radial(0,angle+pi/2,.29,3.45,.18,-10.56,-10.4)
    yield 'sun',shaft(-2.63*sin(angle),4.5+2.63*cos(angle),-10.72,-10.56,.42)


def tower(beat):
    for i in range(5):
        h = 8*i
        for z in (-6,-3,0,3,6):
            yield from wedged_bent(6,z,h,h+8)
        for s in (-1,1):
            for x in (-4,-2,2,4):
                yield 'hashira',block(x-.2,x+.2,h,h+8,s*6-.2,s*6+.2)
            for x in range(-6,7,2):
                yield from mitesaki(x,h+5.8,s*6,s)
            for x in range(-4,5,2):
                for role,m in mitesaki(x,h+5.8,s*6,s):
                    yield role,m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
            yield 'girt',block(-6.2,6.2,h+7.6,h+8,s*6-.22,s*6+.22)
            yield 'girt',block(s*6-.22,s*6+.22,h+7.6,h+8,-5.78,5.78)
            for j in range(40):
                z = -6+j*.3
                if i==4 and -4.8 <= z < -3:
                    continue
                yield 'board',block(*((-5.8,-1.6) if s<0 else (1.6,5.8)),h,h+.15,z,z+.3)
            for j in range(59):
                z = -5.8+j*.2
                yield 'renji',block(s*6-.05,s*6+.05,h+.5,h+5.8,z-.035,z+.035)
            yield 'sill',block(s*6-.12,s*6+.12,h+.15,h+.5,-6,6)
        yield from sori(9,9,8.8 if i==4 else 2.7,5 if i==4 else 1.3,h+7.65)
    yield 'spire',block(-.22,.22,44,49,-.22,.22)
    for z in (-5,-2,4):
        yield 'bed',block(-5.8,5.8,27.6,28,z-.27,z+.27)
        for s in (-1,1):
            yield "prop",block(s*5.5-.2,s*5.5+.2,24.15,27.6,z-.2,z+.2)
    yield 'head',block(-5.8,5.8,36.5,36.9,-4.62,-4.22)
    for role,m in train(beat):
        yield role,m.apply_translation([0,28,0])


def members(beat=73):
    for i in range(3):
        y,z = i*2,-36+i*10
        yield 'plinth',block(-48,48,y-2,y,z,20)
        for j in range(10):
            yield 'approach',block(-4,4,y-2,y-1.8+.2*j,z-4+.4*j,z-3.6+.4*j)
        for s in (-1,1):
            for j in range(4):
                x = s*(6+j*3)
                yield 'marker',block(x-.36,x+.36,y,y+2,z+1,z+1.72)
                yield 'gilt',block(x-.45,x+.45,y+2,y+2.2,z+.91,z+1.81)
    for role,m in tower(beat):
        yield role,m.apply_translation([0,4,0])
    for x in (-29,29):
        for role,m in kondo.members():
            yield role,m.apply_translation([x,4,1])
