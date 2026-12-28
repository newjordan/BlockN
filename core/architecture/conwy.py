"""Conwy tidal great mills. Speculative Welsh oak frames and lantern gearing, Y up, m."""
from math import pi, sin, cos
import numpy as np
import trimesh
from trimesh.creation import cylinder, annulus
from trimesh.transformations import rotation_matrix
from .hida import timber
from .kigumi import block

PITCH = pi/6


def cheek():
    """Twelve sectors, each pierced for a stave; weld radial seams around hub bore."""
    sectors = []
    for i in range(12):
        m = annulus(.1,.25,.16,sections=24)
        v = m.vertices
        outer = np.linalg.norm(v[:,:2],axis=1)>.2
        # Square perimeter mapped onto an annular sector.
        u,w = (v[:,:2]/np.max(abs(v[:,:2]),axis=1)[:,None]).T
        side = outer & np.isclose(abs(w),1)
        m.update_faces(~(side[m.faces].all(1) & (np.ptp(w[m.faces],axis=1)<1e-7)))
        r = .69+.51*u
        v[:,0] += 1
        v[outer,0] = (r*np.cos(w*PITCH/2))[outer]
        v[outer,1] = (r*np.sin(w*PITCH/2))[outer]
        sectors.append(m.apply_transform(rotation_matrix(i*PITCH,[0,0,1])))
    disk = trimesh.util.concatenate(sectors)
    disk.merge_vertices()
    return disk


def hoist(lift):
    if not 0<=lift<=2:
        raise ValueError('beyond gate stops')
    turn = rotation_matrix(lift,[0,0,1])
    disk = cheek().apply_transform(turn)
    for s in (-1,1):
        yield 'disk',disk.copy().apply_translation([0,0,.33*s])
        yield 'bearing',annulus(.186,.38,.32).apply_translation([0,0,.8*s])
        yield 'standard',block(-.23,.23,-9,-.37,.8*s-.16,.8*s+.16)
    yield 'shaft',cylinder(.179,2.6).apply_transform(turn)
    for i in range(12):
        a = lift+i*PITCH
        yield 'stave',cylinder(.1,.94,sections=24).apply_translation([cos(a),sin(a),0])
    yield 'rack',block(1.13,1.53,-4+lift,2+lift,-.2,.2)
    for j in range(-7,4):
        y = (j+.5)*PITCH+lift
        half = PITCH/2-.118
        yield 'tooth',block(.92,1.13,y-half,y+half,-.2,.2)
    for s in (-1,1):
        x = 1.33+3.4*s
        yield 'jamb',block(x-.2,x+.2,-9,1,-.64,.64)
        for z in (-.4,.4):
            yield 'guide',block(x-.5,x+.5,-9,1,z-.18,z+.18)
    for j in range(16):
        y = -8+lift+j*.25
        yield 'gate',block(-1.86,4.52,y,y+.25,-.2,.2)


def wheel():
    yield 'axle',cylinder(.48,10)
    for z in (-1.4,1.4):
        yield 'felloe',annulus(4.8,5.3,.32,sections=64).apply_translation([0,0,z])
        for i in range(16):
            a = i*pi/8
            yield 'spoke',timber((0,0,z),(4.9*cos(a),4.9*sin(a),z),.14)
    for i in range(48):
        yield 'float',block(5.3,6,-.08,.08,-1.65,1.65).apply_transform(rotation_matrix(i*pi/24,[0,0,1]))


def hall():
    for j in range(9):
        z = 4*j-8
        yield 'tie',block(-9,9,10,10.6,z-.25,z+.25)
        yield 'king',block(-.25,.25,10.6,23,z-.24,z+.24)
        for s in (-1,1):
            x = 8*s
            yield 'post',block(x-.35,x+.35,-6,10,z-.35,z+.35)
            yield 'knee',timber((x,5,z),(3*s,10,z),.26)
            yield 'principal',timber((9*s,10,z),(0,23,z),.22)
            yield 'queen',timber((4*s,10.6,z),(4*s,17.2,z),.17)
            yield 'brace',timber((0,11,z),(4*s,17.2,z),.18)
            if j<8:
                yield 'saltire',timber((x,0,z),(x,5,z+4),.14)
                yield 'saltire',timber((x,5,z),(x,0,z+4),.14)
    for s in (-1,1):
        for j in range(1,9):
            x = j*s
            y = 23-j*13/9
            yield 'purlin',block(x-.16,x+.16,y-.2,y+.2,-9,25)
        for j in range(69):
            z = j*.5-9
            yield 'rafter',timber((0,23.48,z),(9*s,10.48,z),.09)
        for j in range(86):
            z = j*.4-9.2
            for i in range(48):
                m = block(i*.2,i*.2+.199,23.68,23.77,z,z+.398)
                m.vertices[:,1] -= m.vertices[:,0]*13/9
                m.vertices[:,0] *= s
                if s<0:
                    m.invert()
                yield 'slate' if (i+j*3)%7 else 'blue',m
        for i in range(64):
            x = -8+i*.25
            z = 8+16*s
            yield 'wattle',block(x,x+.25,10.6,23-abs(x+.125)*13/9,z-.08,z+.08)
            if i%4==0:
                yield 'stud',block(x,x+.13,10.6,23-abs(x+.125)*13/9,z-.16,z+.16)
            yield 'panel',block(8*s-.08,8*s+.08,0,9.9,i*.5-8,i*.5-7.5)
        for y in (0,5,9.6):
            yield 'girt',block(8*s-.22,8*s+.22,y,y+.36,-8,24)
    for j in range(128):
        z = j*.25-8
        yield 'board',block(-8,8,-.24,0,z,z+.25)
        if j%8==0:
            yield 'joist',block(-8,8,-.78,-.24,z,z+.4)
            for x in (-7,0,7):
                yield 'pile',block(x-.32,x+.32,-6,-.78,z,z+.64)
    for role,m in wheel():
        yield role,m.apply_translation([0,1,-12])
    for z in (-15,-9):
        yield 'stock',block(-.59,.59,-6,.52,z-.36,z+.36)


def members():
    yield 'tide',block(-32,32,-9,-4.6,-26,29)
    for x in (-12,12):
        for role,m in hall():
            yield role,m.apply_translation([x,0,0])
    for i in range(6):
        for role,m in hoist(i*.4):
            yield role,m.apply_translation([8*i-20,2,-20])
        x = 8*i-20+1.33
        for j in range(28):
            y = -6+j*.25
            yield 'dam',block(x+3.6,x+4.4,y,y+.25,-20.5,-19.5)
