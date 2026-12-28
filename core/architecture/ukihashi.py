"""Tide court: two rigid gangways swing onto one translating floating quay."""
import math
import numpy as np
import trimesh
from . import renritsu as fort
from .kigumi import block


def eye(width, direction):
    # Stretch the outer half of a bored blank to a square-ended strap.
    m = trimesh.creation.annulus(.126, .27, height=width, sections=48)
    u,v,w = m.vertices.copy().T
    outer = (np.hypot(u,v)>.2) & (u>1e-8)
    k = np.maximum(u[outer]/.78, abs(v[outer])/.27)
    u[outer] /= k
    v[outer] /= k
    m.vertices[:] = np.column_stack((-direction*w,v,direction*u))
    return m


def hinge(angle, direction):
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    pin = trimesh.creation.cylinder(.12,1.12,sections=48)
    yield 'axle',pin.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2,[0,1,0]))
    yield 'tongue',eye(.4,direction).apply_transform(turn)
    for s in (-1,1):
        yield 'fork',eye(.24,-direction).apply_translation([s*.33,0,0])
        cap = trimesh.creation.cylinder(.19,.08,sections=32)
        cap.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2,[0,1,0]))
        yield 'button',cap.apply_translation([s*.6,0,0])


def reach(tide):
    if not -1 <= tide <= 1:
        raise ValueError('outside two metre tidal range')
    return math.asin((4-tide)/20), 14+math.sqrt(400-(4-tide)**2)


def gangway(tide):
    angle,end = reach(tide)
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    turn[:3,3] = [0,6.6,14]
    for s in (-1,1):
        x = 1.55*s
        for y,z,d in [(6.6,14,1),(2.6+tide,end,-1)]:
            for role,m in hinge(angle,d):
                yield role,m.apply_translation([x,y,z])
            a,b = sorted([z-.78*d,z-5.8*d])
            yield 'bearer',block(x-.46,x+.46,y-.27,y+.27,a,b)
        yield 'spine',block(x-.2,x+.2,-.27,.27,.78,19.22).apply_transform(turn)
        for i in range(13):
            z = 1.6+1.4*i
            yield 'stanchion',block(x-.09,x+.09,.4,1.42,z-.09,z+.09).apply_transform(turn)
        yield 'rail',block(x-.11,x+.11,1.42,1.56,1,19).apply_transform(turn)
        for z in (11,12.7):
            yield 'pile',block(x-.34,x+.34,-1,6.33,z-.34,z+.34)
    for i in range(50):
        z = .06+i*.396
        yield 'walk',block(-2,2,.27,.4,z,z+.396).apply_transform(turn)
    for i in range(15):
        z = 8.2+i*.38
        yield 'landing',block(-2,2,6.87,7,z,z+.38)


def quay(tide):
    _,z = reach(tide)
    y = 3+tide
    for x in range(-24,25,4):
        for i in range(9):
            a = x-1.35+i*.3
            hull = block(a,a+.3,y-2.5,y-1,z-.8,z+9)
            hull.vertices[:,2] += np.where(hull.vertices[:,2]<z,1,-1)*(y-1-hull.vertices[:,1])*.7
            yield 'pontoon',hull
    for i in range(7):
        a = z+1+i*1.15
        yield 'wale',block(-26,26,y-1,y-.67,a,a+.34)
    for i in range(-25,26):
        if abs(i) in (20,21,23,24):
            continue
        yield 'runner',block(i-.14,i+.14,y-.67,y-.13,z+.8,z+5.8)
    for i in range(-25,26):
        yield 'runner',block(i-.14,i+.14,y-.67,y-.13,z+5.8,z+8.4)
    for i in range(20):
        a = z+.1+.415*i
        yield 'wharf',block(-26,26,y-.13,y,a,a+.415)


def members(tide=0):
    reach(tide)
    for s in (-1,1):
        mirror = np.diag([-s,1,1,1])
        mirror[0,3] = s*22
        for role,m in fort.main_keep():
            yield role,m.apply_transform(mirror)
        yield from fort.placed(gangway(tide),s*22,0)
    yield from fort.placed(fort.watari(23.6,2),-11.8,0)
    yield from quay(tide)
