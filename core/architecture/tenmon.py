"""Mountain star court. Metres, Y up; the polar shaft points north (+Z)."""
from math import pi, sin, cos, radians
import numpy as np
import trimesh
from .kigumi import block
from .garan import place
from .yakushi import tower


LAT = radians(35)
POLE = trimesh.transformations.rotation_matrix(-LAT,[1,0,0])
POLE[1,3] = 16


def trunnion():
    # From the round journal to a built-up square tenon. Its two cheeks
    # leave a transverse drive whose upper face follows the key taper.
    yield 'rootpin', block(-.31,.31,-.31,.31,9.32,9.51)
    for a,b in ((-.31,-.11),(.11,.31)):
        m = block(-.31,.31,a,b,9.51,9.78)
        seat = np.isclose(m.vertices[:,1],.11)
        m.vertices[seat,1] += .05*m.vertices[seat,0]
        yield 'cheek',m
    yield 'tip', block(-.31,.31,-.31,.31,9.78,10)
    m = block(-1,1,-.11,.11,9.51,9.78)
    top = m.vertices[:,1]>0
    m.vertices[top,1] += .05*m.vertices[top,0]
    yield 'key',m


def arc(radius, depth, width, a, b):
    # Radial end planes, so every pair of consecutive voussoirs meets flush.
    m = block(radius-depth/2,radius+depth/2,0,1,-width/2,width/2)
    r = m.vertices[:,0].copy()
    t = a+(b-a)*m.vertices[:,1]
    m.vertices[:,0] = r*np.cos(t)
    m.vertices[:,1] = r*np.sin(t)
    return m


def rotor():
    yield 'journal',trimesh.creation.cylinder(radius=.46,height=18.64,sections=48)
    for s in (-1,1):
        turn = trimesh.transformations.rotation_matrix(0 if s==1 else pi,[1,0,0])
        for role,m in trunnion():
            yield role,m.apply_transform(turn)
        yield 'hub',trimesh.creation.annulus(r_min=.46,r_max=.86,height=.48).apply_translation([0,0,s*7.46])
    for j in range(12):
        spin = trimesh.transformations.rotation_matrix(j*pi/6,[0,0,1])
        tilt = trimesh.transformations.rotation_matrix(pi/2,[1,0,0])
        for k in range(-17,17):
            m = arc(7.5,.25,.16,k*pi/36,(k+1)*pi/36)
            yield 'meridian',m.apply_transform(spin@tilt)
        yield 'spoke',block(.46,7.375,-.09,.09,-.12,.12).apply_transform(spin)
    for j in range(-5,6):
        t = j*pi/12
        for i in range(96):
            m = arc(7.72,.19,.32 if not j else .14,i*pi/48,(i+1)*pi/48)
            m.vertices[:, :2] *= cos(t)
            m.vertices[:, 2] += (np.linalg.norm(m.vertices[:,:2],axis=1)/cos(t)-7.72)*sin(t)
            yield 'equator' if not j else 'parallel',m.apply_translation([0,0,7.72*sin(t)])
    for i in range(360):
        spin = trimesh.transformations.rotation_matrix(i*pi/180,[0,0,1])
        yield 'degree',block(7.815,8.12 if i%10==0 else 7.91,-.025,.025,-.07,.07).apply_transform(spin)


def instrument(hour=2):
    spin = trimesh.transformations.rotation_matrix(hour*pi/12,[0,0,1])
    for role,m in rotor():
        yield role,m.apply_transform(POLE@spin)
    for s in (-1,1):
        z = s*8.9
        collar = trimesh.creation.annulus(r_min=.48,r_max=.89,height=.21,sections=48)
        yield 'washer',collar.apply_translation([0,0,s*9.405]).apply_transform(POLE)
        for i in range(24):
            m = arc(.71,.46,.8,i*pi/12,(i+1)*pi/12)
            yield 'bush',m.apply_translation([0,0,z]).apply_transform(POLE)
        for d in (-1,1):
            x = d*9.5
            arm = block(*sorted((d*.85,d*10)),-.36,.36,z-.4,z+.4)
            yield 'yoke',arm.apply_transform(POLE)
            # Plumb bents with raked heads cut directly from the arm soffit.
            post = block(x-.36,x+.36,-1,-.36,z-.4,z+.4)
            foot = post.vertices[:,1]==-1
            post.apply_transform(POLE)
            post.vertices[foot,2] -= .64*sin(LAT)
            post.vertices[foot,1] = 6
            yield 'standard',post


def members(hour=2):
    yield from instrument(hour)
    for s in (-1,1):
        yield from place(tower(),23*s,0)
    for x in (-12,-9.5,-6,-3,0,3,6,9.5,12):
        for z in range(-10,11,5):
            yield 'ishi',block(x-.68,x+.68,0,.5,z-.68,z+.68)
            yield 'pier',block(x-.37,x+.37,.5,5,z-.37,z+.37)
        yield 'girder',block(x-.29,x+.29,5,5.5,-11,11)
    for i in range(-22,22):
        yield 'joist',block(-13,13,5.5,5.8,i*.5+.1,i*.5+.4)
    for i in range(-65,65):
        yield 'board',block(i*.2,(i+1)*.2,5.8,6,-11,11)
    for i in range(30):
        z = -23+.4*i
        yield 'tread',block(-3,3,.2*i,.2*(i+1),z,z+.4)
        if i:
            for x in (-2.6,0,2.6):
                yield 'riser',block(x-.14,x+.14,0,.2*i,z+.05,z+.35)
