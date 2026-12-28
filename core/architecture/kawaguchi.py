"""Osaka-inspired river arsenal. Y up; angle in degrees from barred channel."""
from math import pi, radians, sin, cos
import numpy as np
import trimesh
from .kigumi import block
from .osaka import watch
from .renritsu import placed, watari
from .suwa import rope


def wheel(radius, y, depth, teeth=0, phase=0):
    """Square broach shared by drum, flanges and cog wheels. Pitch module 1/8 m."""
    m = trimesh.creation.annulus(.16, radius, depth, sections=8*teeth or 64)
    p = m.vertices[:, :2]
    bore = np.linalg.norm(p, axis=1) < .2
    p[bore] *= .16 / abs(p[bore]).max(1)[:,None]
    if teeth:
        a = np.arctan2(p[~bore,1], p[~bore,0])
        index = np.rint(a*teeth*4/pi).astype(int)
        lift = np.array([.095,.095,-.12,-.12,-.12,-.12,-.12,.095])
        p[~bore] *= (1+lift[(index+phase)%8]/radius)[:,None]
    m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]
    return m.apply_translation([0,y,0])


def windlass():
    for x in (0,3):
        yield 'shaft', block(x-.16,x+.16,0,3.6,-.16,.16)
    yield 'bull', wheel(2,2.75,.4,32)
    yield 'pinion', wheel(1,2.75,.4,16,4).apply_translation([3,0,0])
    yield 'barrel', wheel(.7,1.5,1.6)
    for y in (.6,2.4):
        yield 'flange', wheel(.93,y,.2)
    for i in range(8):
        m = trimesh.creation.torus(.75,.05,major_sections=64,minor_sections=10)
        m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield 'coil', m.apply_translation([0,.8+.1*i,0])
    yield 'crank', block(1.7,4.3,3.6,3.82,-.11,.11)


def boom(angle):
    if not 0 <= angle <= 75:
        raise ValueError('outside boom stops')
    a = radians(angle)
    yield 'pivot', rope([14,-2,-14],[14,2,-14],.25)
    eye = trimesh.creation.annulus(.26,.56,.8,sections=48)
    eye.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    yield 'socket', eye.apply_translation([14,.4,-14])
    def leaf():
        for z in (-.55,0,.55):
            yield 'float', rope([.02,0,z],[13.4,0,z],.27)
        yield 'spine', block(.02,13.44,.27,.75,-.2,.2)
        for i in range(13):
            x = i+.5
            for z in (-.55,.55):
                yield 'chock', block(x-.13,x+.13,.27,.75,z-.18,z+.18)
            yield 'clamp', block(x-.13,x+.13,.75,.95,-.83,.83)
            yield 'stake', block(x-.09,x+.09,.95,1.93,-.09,.09)
        yield 'rail', block(.02,13.25,1.93,2.1,-.1,.1)
    for role,m in leaf():
        x,_,z = m.vertices.T.copy()
        m.vertices[:,0] = 14+(x-14)*cos(a)+z*sin(a)
        m.vertices[:,2] = -14+z*cos(a)-(x-14)*sin(a)
        yield role,m
    # External tangent from the moving tip stake to the last wrap.
    tip = np.array([14-13.5*cos(a),-14+13.5*sin(a)])
    d = tip-[18,4]
    u = .75**2/(d@d)
    end = [18,4]+u*d+np.sqrt(u*(1-u))*np.array([d[1],-d[0]])
    yield 'warp', rope([tip[0],1.5,tip[1]],[end[0],1.5,end[1]],.05)


def bank(angle):
    yield 'quay', block(15,43,-2,0,-23,23)
    yield from placed(windlass(),18,4)
    yield from boom(angle)
    yield from placed(watch(5),28,-8)
    yield from placed(watari(40),39,-20,True)
    # Reserve of horizontal spars on two ranks of skids.
    for z in (11,18):
        for x in (18,23,28,33):
            yield 'skid', block(x-.18,x+.18,0,.4,z-2,z+2)
        for row in range(5):
            for j in range(9-row):
                h = .6+row*np.sqrt(.12)
                t = z+.4*(j-4+row/2)
                yield 'spar', rope([17,h,t],[34,h,t],.2)


def members(angle=0):
    yield 'river', block(-15,15,-2,-.08,-27,27)
    for side in (-1,1):
        for role,m in bank(angle):
            if side<0:
                m.apply_scale([-1,1,1])
            yield role,m
