"""Inle Lake lotus weaving monastery. Interpretive teak pyatthat and looms, Y up."""
from math import pi, sin, cos
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .ayutthaya import bored
from .hida import timber
from .hita import link
from .kigumi import block, sori, wedged_bent
from .ujigawa import spindle


def rocker(x):
    """Three eyes on one continuous balance bar; remove both interior seams."""
    pieces = []
    for i in (-1,0,1):
        m = bored(x-.07,.14)
        z = m.vertices[:,2]
        for s in (-1,1):
            if s*i==1:
                continue
            end = np.isclose(z,.16*s)
            m.update_faces(~end[m.faces].all(1))
            z[end] = s*.32
        pieces.append(m.apply_translation([0,0,i*.64]))
    bar = trimesh.util.concatenate(pieces)
    bar.merge_vertices()
    return bar


def loom(a):
    """Foot bars and upper balances share angle; the two harnesses move in opposition."""
    if abs(a)>.32:
        raise ValueError('treadle stop')
    turn = rotation_matrix(-a,[1,0,0])
    up = rotation_matrix(-pi/2,[1,0,0])
    for s in (-1,1):
        yield 'standard',link(s*1.15-.07,.14,2,.5).apply_transform(up).apply_translation([0,.5,0])
        for y in (.5,2.5):
            yield 'balance',rocker(s).apply_transform(turn).apply_translation([0,y,0])
            yield 'pivot',spindle(s*1.075-.17,s*1.075+.17,y,0,.062)
    for d in (-.64,.64):
        h,z = .5+d*sin(a),d*cos(a)
        for s in (-1,1):
            yield 'heald',link(s*.85-.07,.14,2).apply_transform(up).apply_translation([0,h,z])
            for y in (h,h+2):
                yield 'pin',spindle(s*.925-.17,s*.925+.17,y,z,.062)
        for dy in (0,.56,1.44):
            yield 'treadle' if not dy else 'harness',block(-.78,.78,h+dy-.05,h+dy+.05,z-.09,z+.09)
        for j in range(-18,19):
            x = j*.04
            yield 'silk',block(x-.008,x+.008,h+.61,h+1.39,z-.008,z+.008)
            yield 'eye',block(x-.018,x+.018,h+.98,h+1.02,z-.022,z+.022)


def shrine(main):
    for z in range(-9,10,3):
        for x in range(-9,10,3):
            yield 'pile',block(x-.22,x+.22,-5,-.55,z-.22,z+.22)
            if x<9:
                yield 'brace',timber((x,-4,z+.32),(x+3,-.65,z+.32),.1)
        yield 'cap',block(-10,10,-.55,-.15,z-.24,z+.24)
    for i in range(100):
        yield 'board',block(-10+i*.2,-9.804+i*.2,-.15,0,-10,10)
    height = 10 if main else 6
    for z in range(-9,10,3):
        yield from wedged_bent(9,z,0,height)
        for s in (-1,1):
            x = 9*s
            yield 'knee',timber((x,height-2,z),(x-1.6*s,height-.65,z),.12)
    for s in (-1,1):
        yield 'plate',block(9*s-.22,9*s+.22,height,height+.42,-10,10)
    if not main:
        for x in (-5,0,5):
            for z in (-6,0,6):
                for role,m in loom(.28 if x else -.28):
                    yield role,m.apply_translation([x,0,z])
    else:
        for x in (-5,5):
            for z in (-5,5):
                yield 'gilt',block(x-.35,x+.35,0,height+.42,z-.35,z+.35)
    tiers = 7 if main else 3
    y = height+.6
    for i in range(tiers):
        r = 11-i*(1.4 if main else 3.5)
        neck = .36 if i==tiers-1 else r-(3 if main else 5)
        yield from sori(r,r,r-neck,2.6,y,7)
        y += 2.6
        if i<tiers-1:
            n = round(neck*6)
            for side in range(4):
                rot = rotation_matrix(side*pi/2,[0,1,0])
                for j in range(n):
                    x = neck*((2*j+1)/n-1)
                    yield 'gilt' if j%4==0 else 'screen',block(x-.12,x+.12,y,y+1.1,neck-.15,neck+.15).apply_transform(rot)
            y += 1.1
    yield 'spire',block(-.36,.36,y-.5,y+4,-.36,.36)
    for j in range(8):
        w = 1.3-.14*j
        yield 'gilt',block(-w,w,y+.45*j,y+.45*j+.16,-w,w)


def walk(length):
    for s in (-1,1):
        yield 'cap',block(0,length,-.55,-.15,s*1.6-.2,s*1.6+.2)
        yield 'rail',block(0,length,1,1.14,s*1.9-.08,s*1.9+.08)
        for i in range(length):
            x = i+.5
            yield 'screen',block(x-.07,x+.07,0,1,s*1.9-.07,s*1.9+.07)
            if i%3==0:
                yield 'pile',block(x-.2,x+.2,-5,-.55,s*1.6-.2,s*1.6+.2)
    for i in range(length*5):
        yield 'board',block(i*.2,i*.2+.196,-.15,0,-2,2)


def members():
    yield 'lake',block(-45,45,-3.2,-3,-32,32)
    yield from shrine(True)
    for s in (-1,1):
        for z in (-13,13):
            for role,m in shrine(False):
                yield role,m.apply_translation([26*s,0,z])
            for role,m in walk(6):
                yield role,m.apply_translation([13*s-3,0,z*8/13])
        for role,m in walk(6):
            yield role,m.apply_transform(rotation_matrix(-pi/2,[0,1,0])).apply_translation([26*s,0,-3])
