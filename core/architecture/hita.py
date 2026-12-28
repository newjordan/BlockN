"""Hita river festival study. Conjectural self-levelling fire booms, Y up, metres."""
from math import sin, cos, pi
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .ayutthaya import AXIS, bored
from .chichibu import roundwood
from .hida import timber
from .kigumi import block
from .onbashira import canopy


def link(x,width,length,tail=.16):
    """Fuse the two square-ended eye stocks at their common mid-section."""
    halves = []
    for end in (0,length):
        m = bored(x,width)
        z = m.vertices[:,2]
        cut = np.isclose(z,-.16 if end else .16)
        m.update_faces(~cut[m.faces].all(1))
        if not end:
            z[np.isclose(z,-.16)] = -tail
        z += end
        z[cut] = length/2
        halves.append(m)
    beam = trimesh.util.concatenate(halves)
    beam.merge_vertices()
    return beam


def boom(a):
    if not -.15<=a<=.6:
        raise ValueError('outside trim range')
    lift = rotation_matrix(-a,[1,0,0])
    up = rotation_matrix(-pi/2,[1,0,0])
    for y in (0,.84):
        yield 'spar',link(-.1,.2,3.6).apply_transform(lift).apply_translation([0,y,0])
    for end in (0,1):
        pos = np.array([0,3.6*sin(a),3.6*cos(a)])*end
        for x in (-.254,.104):
            m = link(x,.15,.84,.58 if end else 2.4)
            yield 'fork' if end else 'mast',m.apply_transform(up).apply_translation(pos)
        for y in (0,.84):
            m = roundwood(.062,.62,0,-.31,0).apply_transform(AXIS)
            yield 'pin',m.apply_translation(pos+[0,y,0])


def skiff(a):
    for i in range(-12,12):
        def sheer(m):
            x,y,z = m.vertices.T
            t = (abs(z)/6)**3
            x *= 1-.88*t
            y += .84*t*t
            return m
        z = i/2
        yield 'bottom',sheer(block(-.8,.8,-.32,-.19,z,z+.5))
        for s in (-1,1):
            for j in range(6):
                y = -.19+j*.14
                m = block(-.06,.06,y,y+.14,z,z+.5)
                m.vertices[:,0] += s*(.74+.55*(m.vertices[:,1]+.19))
                yield 'wale' if j==5 else 'strake',sheer(m)
        if -9<=i<9:
            yield 'board',sheer(block(-1,1,.29,.4,z,z+.5))
    yield 'step',block(-.72,.72,.4,.59,2.6,3.4)
    for role,m in boom(a):
        yield role,m.apply_translation([0,2.99,3])
    p = np.array([0,2.99+3.6*sin(a),3+3.6*cos(a)])
    yield 'bail',block(-.7,.7,-.7,-.58,-.11,.11).apply_translation(p)
    for j in range(16):
        u,v = cos(j*pi/8),sin(j*pi/8)
        yield 'basket',timber((.62*u,-.98,.62*v),(.38*u,-1.57,.38*v),.028).apply_translation(p)
        if j in (0,8):
            yield 'hanger',timber((.62*u,-.7,0),(.62*u,-.98,0),.038).apply_translation(p)
    for h,r in [(-1.57,.4),(-1,.64)]:
        yield 'basket',roundwood(r,.06,0,h,0,r-.06).apply_translation(p)
    yield 'coal',roundwood(.36,.18,0,-1.57,0).apply_translation(p)
    for j in range(9):
        m = trimesh.creation.cone(.14,.54+.18*sin(j*5),sections=8)
        yield 'flame',m.apply_transform(rotation_matrix(-pi/2,[1,0,0])).apply_translation(
            p+[.22*cos(j*2),-1.39,.22*sin(j*2)])


def gallery(h):
    for x in range(-10,11,4):
        for z in (-6,0,6):
            yield 'pile',block(x-.25,x+.25,-1,h-1,z-.25,z+.25)
            for j in range(5):
                w,d = .41+.21*j,.21
                if j%2:
                    w,d = d,w
                yield 'arm',block(x-w,x+w,h-1+j*.2,h-.8+j*.2,z-d,z+d)
            yield 'brace',timber((x,h-4,z),(x,h,z+(2 if z<1 else -2)),.14)
        yield 'truss',block(x-.16,x+.16,h,h+.44,-7.6,7.6)
        yield 'king',block(x-.2,x+.2,h+.44,h+4.7,-.2,.2)
        yield 'rake',timber((x,1.86,6),(x,7.86,-6),.14)
        if x==10:
            continue
        for j in range(20):
            z,y = 6-.6*j,2+.3*j
            yield 'seat',block(x,x+4,y,y+.14,z-.6,z)
            yield 'riser',block(x,x+4,y-.3,y,z-.09,z)
        for j in range(16):
            u = x+j/4
            yield 'renji',block(u,u+.07,8,h,-6.1,-6)
        for j in range(8):
            u = x+.25+.5*j
            yield 'cord',block(u-.02,u+.02,h-1,h,6.98,7.02)
            yield 'lantern',roundwood(.19,.58,u,h-1.58,7)
    for z in (-6,0,6):
        for y in (1.4,4.4,7.4,h):
            yield 'tie',block(-11,11,y,y+.32,z-.16,z+.16)
    yield "fascia",block(-11,11,h,h+.24,6.91,7.09)
    yield 'plate',block(-11,11,h+4.7,h+5,-.2,.2)
    yield from canopy(12,8,h,5)


def members():
    yield 'river',block(-40,40,-1.3,-1,-22,19)
    for i in range(12):
        for role,m in skiff(.225+.375*sin(i*pi/6)):
            yield role,m.apply_translation([(i-5.5)*6,-1,6+4*cos(i*pi/6)])
    for x in (-24,0,24):
        for role,m in gallery(17 if not x else 11):
            yield role,m.apply_translation([x,0,-12])
