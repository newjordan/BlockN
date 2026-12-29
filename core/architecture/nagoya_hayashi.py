"""Nagoya Hayashi — conjectural terraced karakuri orchestra, metres Y up.
Two independent Grashof chains per drum. Prescribed speed, no impact dynamics.
"""
from functools import partial
import numpy as np
import trimesh
from . import renritsu, yamahoko
from .nagoya_enso import beam, rod
from .himeji_taiko import taiko
from .kigumi import block

SITES = [(18+9*i,5+3*k,-34+7*k) for k in range(3) for i in range(-2,3)]
D,C,B,R = 1.8,.4,1.55,1.2
# At bottom dead centre crank and connecting rod are collinear.
LOW = np.arccos(((B+C)**2-D**2-R**2)/(2*D*R))
START = np.arctan2(R*np.sin(LOW),D+R*np.cos(LOW))
SKIN = -2.25*np.cos(LOW)-.18


def bar(length,z,r):
    m = beam(1,z,r)
    x = m.vertices[:,0]
    mid = np.isclose(x,.6)
    x[x>.601] += length-1.2
    x[mid] = length/2
    return m


def lever(crank,r=.065):
    length = C if crank else R
    yield 'crank' if crank else 'rocker',bar(length,0,r)
    yield 'peg',rod(length,-.31,.1,r)
    for z in (-.35,.1):
        yield 'cap',rod(length,z,z+.04,.105)
    if not crank:
        yield 'bachi',block(-.064,.064,-2.09,-.16,-.06,.06)
        for j in range(9):
            y = -1.95+.064*j
            yield 'wrap',block(-.071,.071,y,y+.034,-.07,-.06)
        yield 'mallet',trimesh.creation.icosphere(subdivisions=2,radius=.18).apply_transform(trimesh.transformations.rotation_matrix(-LOW,[0,0,1])).apply_translation([0,-2.25,0])


def link(r=.065):
    yield 'link',bar(B,-.21,r)


def seat(r=.065):
    yield 'pin',rod(0,-.1,.32,r)
    yield 'boss',rod(0,-.14,-.1,.105)
    yield 'bearing',beam(0,.22,r)
    yield 'standard',block(-.16,.16,-4,-.16,.14,.3)


def groups(t):
    for j,site in enumerate(SITES):
        for h in range(2):
            base = np.broadcast_to(np.add(site,[0,0,h-.5]),(len(t),3))
            a = START+np.pi*(2*t+h+j/5)
            drive = base-[D,0,0]
            p = drive+C*np.column_stack((np.cos(a),np.sin(a),0*t))
            x,y,_ = (p-base).T
            d = np.hypot(x,y)
            u = np.arctan2(-y,-x)+np.pi-np.arccos((d*d+R*R-B*B)/(2*d*R))
            b = np.arctan2(R*np.sin(u)-y,R*np.cos(u)-x)
            yield drive,a,partial(lever,True)
            yield p,b,link
            yield base,u,partial(lever,False)


def moving():
    for pos,a,parts in groups(np.zeros(1)):
        for role,m in parts():
            yield role,m.apply_transform(trimesh.transformations.rotation_matrix(a[0],[0,0,1])).apply_translation(pos[0])


def dais():
    for x in (-D,0):
        for z in (-.5,.5):
            for role,m in seat():
                yield role,m.apply_translation([x,0,z])
    for role,m in taiko():
        yield role,m.apply_scale(.83).apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0])).apply_translation([2.18,SKIN-1.328,0])
    for x in (1.4,2.96):
        yield 'stand',block(x-.14,x+.14,-4,SKIN-2.656,-1,1)
    for j in range(28):
        z = j*.25-3.5
        yield 'deck',block(-3.5,5.5,-4.15,-4,z,z+.248)


def members():
    yield from renritsu.members()
    yield 'court',block(-17,55,-.5,0,-41,-12)
    for x,y,z in SITES:
        for role,m in dais():
            yield role,m.apply_translation([x,y,z])
        for u in (x-3,x+1,x+5):
            yield 'girder',block(u-.18,u+.18,y-4.5,y-4.15,z-3.5,z+3.5)
            for w in (z-3,z,z+3):
                yield 'post',block(u-.17,u+.17,0,y-4.5,w-.17,w+.17)
        for j in range(15):
            u = x-3.3+.58*j
            yield 'valance' if j%2 else 'silk',block(u,u+.56,y-4.87,y-4.15,z-3.51,z-3.46)
    for s in (-1,1):
        for j in range(5):
            for role,m in yamahoko.float_frame('valance' if j%2 else 'indigo'):
                yield role,m.apply_translation([19+s*27,0,-37+j*5.7])
    yield from moving()
