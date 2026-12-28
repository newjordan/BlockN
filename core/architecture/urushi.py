"""Urushi palace: terraced humid rooms with hand-indexed curing trees. Y up."""
from math import pi
import numpy as np
import trimesh
from .kigumi import block, sori, wedged_bent, tokyo
from .renritsu import placed, turret
from .uto import bored


def hub():
    # Three parallel pegs: outer pair bind the cheeks to the packing rails,
    # centre peg transfers the shelf weight through the square spindle.
    yield 'spindle', bored(-.16,.16,-.5,.5,-.16,.16,0)
    for x in (-.31,.31):
        yield 'packing', bored(x-.15,x+.15,-.15,.15,-.16,.16,x)
    for z in (-.46,.16):
        pieces = []
        for x in (-.31,0,.31):
            w = .15 if x else .16
            part = bored(x-w,x+w,-.15,.15,z,z+.3,x)
            internal = np.isclose(abs(part.triangles[:,:,0].mean(axis=1)),.16)
            part.update_faces(~internal)
            pieces.append(part)
        cheek = trimesh.util.concatenate(pieces)
        cheek.merge_vertices()
        yield 'cheek',cheek
    for x in (-.31,0,.31):
        yield 'peg', block(x-.04,x+.04,-.04,.04,-.55,.55)


def shelf():
    yield from hub()
    for i in range(8):
        turn = trimesh.transformations.rotation_matrix(i*pi/4,[0,1,0])
        stock = [('arm',block(-.085,.085,.15,.27,.32,1.95)),
                 ('tray',block(-.41,.41,.27,.34,1.04,2.04)),
                 ('lacquer',block(-.35,.35,.34,.46,1.1,1.98)),
                 ('gold',block(-.32,.32,.46,.47,1.13,1.95)),
                 ('lid',block(-.3,.3,.47,.49,1.15,1.93))]
        for role,m in stock:
            yield role,m.apply_transform(turn)


def tree(angle):
    turn = trimesh.transformations.rotation_matrix(angle,[0,1,0])
    for i in range(5):
        for role,m in shelf():
            yield role,m.apply_transform(turn).apply_translation([0,i+.65,0])
    for y in (0,5.15):
        yield 'pivot',trimesh.creation.cylinder(radius=.15,segment=[[0,y,0],[0,y+.15,0]])


def chamber(phase, *, furnished=True):
    for x in range(-12,13,6):
        yield from placed(wedged_bent(4,0,0,5.3),x,0,True)
        yield 'capbeam',block(x-.24,x+.24,5.3,5.56,-4.3,4.3)
        if furnished:
            yield from placed(tree(phase+x*pi/48),x,0)
        for s in (-1,1):
            yield from tokyo(x,5.56,4*s,s)
    for s in (-1,1):
        z = 4*s
        yield 'keta',block(-14.5,14.5,6.2,6.46,z-.25,z+.25)
        for x in range(-9,10,6):
            if s<0 and x==-3:
                continue
            yield 'paper',block(x-2.8,x+2.8,0,5.3,z-.03,z+.03)
            for j in range(-13,14):
                c = x+.2*j
                yield 'lath',block(c-.025,c+.025,0,5.3,z+s*.06-.03,z+s*.06+.03)
            for j in range(11):
                yield 'slat',block(x-2.8,x+2.8,j*.48,j*.48+.06,z+s*.12-.03,z+s*.12+.03)
        yield "lintel",block(14.4*s-.1,14.4*s+.1,5.3,6.2,-4.2,4.2)
        for j in range(32):
            yield 'shutter',block(14.4*s-.08,14.4*s+.08,0,5.3,-4+j*.25,-3.75+j*.25)
    for x in range(-9,10,3):
        yield 'king',block(x-.14,x+.14,6.7,10,-.16,.16)
        yield 'tie',block(x-.16,x+.16,6.46,6.7,-4.2,4.2)
    yield from sori(15,6,5.9,3.54,6.46,9)
    yield 'ridge',block(-9.3,9.3,10,10.36,-.22,.22)


def members():
    for level in range(3):
        z,y = level*13,level*4
        for role,m in chamber(level*pi/12):
            yield role,m.apply_translation([0,y,z])
        for j in range(y+3):
            yield 'ishi',block(-17,17,y-j-1,y-j,z-6.5,z+6.5)
        if level:
            for s in (-1,1):
                for i in range(20):
                    a = z-13.5+i*.35
                    yield 'tread',block(s*15.5-1.4,s*15.5+1.4,y-4,y-3.8+i*.2,a,a+.35)
    for s in (-1,1):
        yield from placed(turret(s,False,5),26*s,13)
        yield 'ishi',block(26*s-9,26*s+9,-3,0,4,22)
