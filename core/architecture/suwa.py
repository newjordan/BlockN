"""Suwa-inspired renewal festival; twin syncretic halls and static lifting rigs."""
from math import pi
import numpy as np
import trimesh
from . import kondo
from .kigumi import block, wedged_bent


def rope(a,b,r=.075):
    return trimesh.creation.cylinder(r,segment=[a,b],sections=16)


def ring(radius, tube, y, z, horizontal=False):
    m = trimesh.creation.torus(radius,tube,major_sections=48,minor_sections=12)
    if horizontal:
        m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    return m.apply_translation([0,y,z])


def shears():
    # Rake each cheek AND its mortise, tongue and opposing keys by 1 in 4.
    for role,m in wedged_bent(1.4,0,.2,8):
        m.vertices[:] *= 2
        x,y,_ = m.vertices.T
        x[:] += np.sign(x)*(16-y)/4
        yield {'hashira':'shear','nuki':'yoke','kusabi':'drive'}[role],m
    for s in (-1,1):
        yield 'sole',block(6.7*s-.8,6.7*s+.8,0,.4,-1,1)
        yield 'fall',rope([s*1.3,3,0],[s*1.3,14.7,0],.1)
        for z in (-5,5):
            yield 'stay',rope([s*3,14,z*.08],[s*7,0,z])
    # A lifting collar picked up by the rope falls.
    yield 'sling',ring(1.3,.1,3,0)


def haul():
    yield 'trunk',rope([0,3,-13],[0,3,13],1.2)
    for s in (-1,1):
        x = s*1.65
        runner = block(x-.26,x+.26,0,.52,-13,13)
        runner.vertices[runner.vertices[:,1]==0,2] *= 12/13
        yield 'runner',runner
        yield 'tow',rope([x,.74,-11],[s*.35,.24,-20])
        for role,m in shears():
            yield role,m.apply_translation([0,0,s*7])
    for j in range(-11,12,2):
        if abs(j)==7:
            continue
        yield 'bolster',block(-2.3,2.3,.52,1.04,j-.22,j+.22)
        for s in (-1,1):
            cheek = block(*sorted((s*.2,s*1.9)),1.04,1.54,j-.22,j+.22)
            cheek.vertices[cheek.vertices[:,1]>1.1,0] += .35*s
            yield 'chock',cheek


def pillar():
    yield 'ishi',block(-2,2,0,.5,-2,2)
    yield 'onbashira',trimesh.creation.cylinder(1.2,segment=[[0,.5,0],[0,34.5,0]],sections=48)
    for y in (5,29,33):
        for i in range(4):
            yield 'binding',ring(1.29,.09,y+i*.18,0,True)
        for i in range(12):
            angle = i*pi/6
            for j in range(4):
                paper = block(-.12,.12,y-.09-(j+1)*.32,y-.09-j*.32,1.24,1.27)
                paper.vertices[:,0] += .19*(j%2)
                yield 'shide',paper.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,1,0]))


def members():
    for s in (-1,1):
        for stock,x,z in [(kondo.members(),22*s,0),(haul(),22*s,-32),
                          (pillar(),44*s,18),(pillar(),44*s,-18)]:
            for role,m in stock:
                yield role,m.apply_translation([x,0,z])
