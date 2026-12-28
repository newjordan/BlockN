"""Hoshimi — split copper sky vault over an octagonal calendar auditorium.
Metres, Y up. Azimuth in degrees; both shells follow the same sight line.
"""
from math import pi, radians, cos
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from . import tenmon, rinzoden
from .kigumi import block
from .kyozo import turn
from .uto import bored
from .yumedono import sector, drum


def truck(spin=0):
    wheel = trimesh.creation.annulus(.162,.64,.58,sections=96)
    yield 'wheel',wheel.apply_transform(rotation_matrix(spin,[0,0,1]))
    yield 'axle',trimesh.creation.cylinder(.16,.62,sections=96)
    for s in (-1,1):
        rot = rotation_matrix((1-s)*pi/2,[0,1,0])
        # Square ends pass through the pendant cheeks. Cross keys bear on
        # their outside faces; mating slots run perpendicular to the axle.
        cheek = bored(-.19,.19,-.17,.39,.31,.55,0).apply_scale([2.5,2.5,1])
        end = bored(.31,.83,-.1,.1,-.1,.1,.59)
        end.apply_transform(rotation_matrix(-pi/2,[0,1,0]))
        key = block(-.36,.36,-.04,.04,.55,.63)
        for role,m in [('cheek',cheek),('stub',end),('cotter',key)]:
            yield role,m.apply_transform(rot)


def course(r,w,y,h,a,b):
    m = tenmon.arc(r,w,h,radians(a-90),radians(b-90))
    return m.apply_transform(rotation_matrix(pi/2,[1,0,0])).apply_translation([0,y+h/2,0])


def vault(azimuth):
    for i in range(-70,71,10):
        for role,m in truck(radians(azimuth)*20/.64):
            yield from turn([(role,m.apply_translation([0,37.24,-20]))],radians(-i))
    for i in range(-75,75,2):
        yield 'runner',course(20,1.88,38.215,.785,i,i+2)
        for j in range(36):
            # Elliptical meridian. Radial ribs and copper pans share the
            # same ruled surface even at the narrowing oculus.
            for role,w,d in [('rib',.48,0),('copper',.14,.48)]:
                inset = .68 if role=='rib' and i not in (-75,73) else 0
                m = course(20+d+w/2,w,j,1,i+inset,i+2-inset)
                v = m.vertices
                r = np.hypot(v[:,0],v[:,2])
                radius = 20*np.cos(v[:,1]*1.43/36)+r-20
                v[:,[0,2]] *= (radius/r)[:,None]
                v[:,1] = 39+v[:,1]*.48
                yield role,m
        yield 'crown',course(20*cos(1.43)+.31,.62,56.28,.48,i,i+2)


def gallery():
    for role,m in rinzoden.gallery():
        if role=='plate' and m.bounds[0,1]>16:
            break
        yield role,m.apply_scale(2.)
    yield 'bed',sector(17.4,22.2,34.8,36)
    for i in range(45):
        yield 'track',course(20,.92,36,.6,i-22.5,i-21.5)
    for i in range(12):
        u = i/6-1
        yield 'step',sector(1,11,-.24,0,u,u+1/6)
    for i in range(4):
        yield 'mast',sector(9,9.65,0,18.4,i*.5-.82,i*.5-.72)
    yield 'deck',sector(1,12.7,18.4,19)


def members(azimuth=0):
    for j in range(12):
        yield 'ishi',drum(41-j*.55,-12.24+j,-11.24+j)
    for i in range(8):
        yield from turn(gallery(),i*pi/4)
    yield 'core',drum(1,-.24,19)
    for role,m in tenmon.instrument():
        yield role,m.apply_translation([0,13,0])
    for a in (azimuth,azimuth+180):
        yield from turn(vault(azimuth),radians(a))
