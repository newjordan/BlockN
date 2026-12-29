"""Kawagoe Mawari — interpretive two-storey festival theatres, metres Y up.
The conical rollers share a virtual apex at the kingpin. Ideal pitch-line
rolling is prescribed; segmented tracks approximate the cone by facets.
"""
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .kigumi import block, sori
from .woolhall import cut_stock
from .takayama_shishi import oval

SITES = [(20+10*i,2.64,-25-abs(i)) for i in range(-5,6)]
X,Y = [1,0,0],[0,1,0]
PITCH = np.pi/16
SLOPE = .1


def lock(w=.06):
    yield 'bed',cut_stock([-2,-.15,.15,2],[-.56,-.28],[-2,-.15,.15,2],lambda i,j,k:i!=1 or k!=1)
    yield 'king',cut_stock([-.15,.15],[-.56,.46,.59,.72],[-.15,-w,w,.15],lambda i,j,k:j!=1 or k!=1)
    yield 'kusabi',block(-.52,.52,.46,.59,-w,w)
    disk = trimesh.creation.annulus(.222,2.18,height=.18,sections=64)
    yield 'turntable',disk.apply_transform(rotation_matrix(np.pi/2,X)).apply_translation([0,.37,0])


def race(s):
    for j in range(32):
        m = block(1.24,1.76,.1,.28,-1,1)
        x,y,z = m.vertices.T
        z *= x*np.tan(PITCH/2)
        y[y<.2] = SLOPE*x[y<.2]
        if s<0:
            m.apply_transform(rotation_matrix(np.pi,X))
        yield 'shoe' if s>0 else 'track',m.apply_transform(rotation_matrix(j*PITCH,Y))


def roller():
    m = trimesh.creation.cylinder(1,height=.4,sections=64)
    m.apply_transform(rotation_matrix(np.pi/2,Y)).apply_translation([1.5,0,0])
    m.vertices[:,1:] *= SLOPE*m.vertices[:,0,None]
    yield 'roller',m
    yield 'button',block(1.7,1.72,-.025,.025,-.14,.14)


def theatre(color):
    yield from race(1)
    yield list(lock())[-1]
    for k,r in enumerate((1.42,1.14)):
        y = .46+3.2*k
        if k:
            for i in range(20):
                z = (i-10)*.19
                yield 'board',block(-1.9,1.9,y-.16,y,z,z+.19)
        for side in range(4):
            turn = rotation_matrix(side*np.pi/2,Y)
            def add(role,m):
                return role,m.apply_transform(turn)
            yield add('pillar',block(r-.12,r+.12,y,y+2.76,-r-.12,-r+.12))
            yield add('lintel',block(-r-.12,r+.12,y+2.76,y+3.04,-r-.12,-r+.12))
            yield add('gold',block(-r,r,y+.83,y+.92,-r-.08,-r+.08))
            for j in range(-7,8):
                x = j*(r-.12)/7.5
                yield add(color if j%2 or side else 'silk',block(x-.07,x+.07,y,y+.83,-r-.035,-r+.035))
                if side==2:
                    yield add('renji',block(x-.03,x+.03,y+.92,y+2.76,-r-.04,-r+.04))
                if j%2:
                    yield add('cord',block(x-.02,x+.02,y+2.47,y+2.76,-r-.02,-r+.02))
                    role,m = oval('lantern',[x,y+2.3,-r],[.122,.19,.122])
                    yield add(role,m)
    yield 'crown',block(-1.6,1.6,6.7,6.95,-1.6,1.6)
    yield from sori(2.36,2.62,2.23,1.48,6.92)
    yield 'ridge',block(-.15,.15,8.4,8.79,-.86,.86)
    yield 'gold',block(-.07,.07,8.79,11.5,-.07,.07)
    for j in range(14):
        yield color if j%4 else 'silk',block(.07,1.48,9.23+.16*j,9.39+.16*j,-.04,.04)
    yield oval('gold',[0,11.63,0],[.24]*3)


def fixed():
    yield from renritsu.members()
    yield 'street',block(-40,80,-.3,0,-36,-12)
    for x,y,z in SITES:
        for role,m in yamahoko.chassis():
            yield role,m.apply_translation([x,0,z])
        for role,m in list(lock())[:-1]+list(race(-1)):
            yield role,m.apply_translation([x,y,z])


def groups(t):
    for j,site in enumerate(SITES):
        a = (-1)**j*np.pi*(1-np.cos(t*np.pi/5))
        yield 'stage',site,a,theatre(('beni','indigo','jade')[j%3])
        yield 'orbit',site,a/2,()
        for i in range(16):
            yield 'yaw',[0,0,0],0*t+2*i*PITCH,()
            yield 'spin',[0,0,0],-a/(2*SLOPE),roller()


def members():
    yield from fixed()
    frames = {}
    for kind,p,a,parts in groups(np.zeros(1)):
        f = rotation_matrix(a[0],X if kind=='spin' else Y)
        f[:3,3] = p
        if kind in ('yaw','spin'):
            f = frames['orbit' if kind=='yaw' else 'yaw']@f
        frames[kind] = f
        for role,m in parts:
            yield role,m.apply_transform(f)
