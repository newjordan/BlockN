"""Hida spring review, imaginary rising crescent of seven yatai sheds. Y up."""
from math import pi, tan
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .dashi import puppet, wheel
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent


FLAT = .36
HALF = FLAT*tan(pi/8)


def drum():
    """Relieve the upper flat along its two adjacent mitres for a rising key."""
    verts, faces = [], []
    for x in (-.6,.6):
        h = .08+.05*x
        for j in range(32):
            side = (j//4)*pi/4
            t = HALF*(j%4/2-1)
            c,s = np.cos(side),np.sin(side)
            y,z = FLAT*c-t*s, FLAT*s+t*c
            if j<=4:
                y,z = FLAT+h,(j/2-1)*(HALF-h)
            a = (j-2)*pi/16
            verts.extend([(x,y,z),(x,np.cos(a),np.sin(a))])
    for i in range(0,64,2):
        j = (i+2)%64
        for a,b,c,d in [(i,j,j+1,i+1),(i+64,i+65,j+65,j+64),
                        (i,i+64,j+64,j),(i+1,j+1,j+65,i+65)]:
            faces.extend([(a,b,c),(a,c,d)])
    shell = trimesh.Trimesh(verts,faces,process=False)
    shell.fix_normals()
    yield 'drum',shell
    key = block(-.8,.8,0,1,-1,1)
    x,y,z = key.vertices.T
    y *= .08+.05*x
    z *= HALF-y
    y += FLAT
    yield 'key',key


def windlass(angle):
    turn = rotation_matrix(angle,[1,0,0])
    axle = trimesh.creation.cylinder(FLAT/np.cos(pi/8),6,sections=8)
    axle.apply_transform(rotation_matrix(pi/2,[0,1,0]))
    yield 'octagon',axle.apply_transform(rotation_matrix(angle+pi/8,[1,0,0]))
    for s in (-1,1):
        yield 'neck',rod((3*s,0,0),(3.6*s,0,0),.25)
        for role,m in drum():
            yield role,m.apply_translation((2*s,0,0)).apply_transform(turn)


def float_stage(lift,color):
    for z in (-3,3):
        yield 'axle',block(-4.36,4.36,1.78,2.22,z-.22,z+.22)
        for turn in (0,2):
            yield from place(wheel(),0,z,turn)
    for x in (-3,0,3):
        yield 'runner',block(x-.25,x+.25,2.22,2.8,-6,6)
    for j in range(40):
        z = j/4-5
        yield 'board',block(-3.7,3.7,2.8,3,z,z+.249)
    for role,m in windlass(lift):
        yield role,m.apply_translation((0,13,1))
    for s in (-1,1):
        x = s*3.3
        yield 'bearing',block(x-.24,x+.24,3,12.75,.68,1.32)
        yield 'cord',rod((2*s,13,0),(2*s,4+lift,0),.04)
        for z in (-4,4):
            yield 'red',block(x-.2,x+.2,3,14,z-.2,z+.2)
            yield from tokyo(x,14,z,z/4)
        yield 'keta',block(x-.24,x+.24,14.64,15,-5,5)
        for j in range(32):
            z = j/4-4
            yield 'gold' if j%4==0 else color,block(x-.06,x+.06,3,4.6,z,z+.24)
            yield 'renji',block(x-.06,x+.06,10,12,z,z+.09)
        for h in (4.6,10,12):
            yield 'red',block(x-.13,x+.13,h,h+.18,-4,4)
    yield 'stage',block(-2.6,2.6,3.65+lift,4+lift,-2,2)
    for role,m in puppet(color):
        yield role,m.apply_translation((0,4+lift,0))
    yield from sori(5,6,4.9,4,14,14)
    yield 'gold',block(-.22,.22,18,18.6,-1.5,1.5)


def shed(i):
    head = 23+2*(3-abs(i))
    yield 'ishi',block(-10,10,-.6,0,-14,14)
    yield from float_stage(4-abs(i),'red' if i%2 else 'indigo')
    for z in range(-12,13,4):
        yield from wedged_bent(8,z,0,head)
        for s in (-1,1):
            x = s*8
            yield from tokyo(x,head,z,s)
            yield 'brace',rod((x,head-6,z),(x*.53,head-.47,z),.27)
            if z==12:
                continue
            for y in (1,7,14,head-5):
                yield 'red',block(x-.18,x+.18,y,y+.3,z,z+4)
            for j in range(16):
                t = z+j/4
                yield 'renji',block(x-.06,x+.06,14,head-5,t,t+.11)
            for y in (5,12):
                yield 'cord',rod((x,y+2,z+2),(x,y,z+2),.05)
                yield 'lamp',trimesh.creation.icosphere(1,.72).apply_scale([1,1.5,1]).apply_translation((x,y,z+2))
    for x in (-8,8):
        yield 'keta',block(x-.24,x+.24,head+.64,head+1,-13,13)
    for z in (-4,0,4):
        yield 'king',block(-.25,.25,head-.39,head+8,z-.25,z+.25)
        for x in (-8,8):
            yield 'spar',rod((x,head+1,z),(0,head+8,z),.2)
    yield from sori(11,15,10.8,8,head,24)
    yield 'ridge',block(-.32,.32,head+8,head+8.7,-5,5)
    for s in (-1,1):
        yield 'gold',rod((0,head+8.4,4*s),(0,head+11,6*s),.36)


def members():
    yield 'approach',block(-84,84,-1,-.6,-30,46)
    for i in range(-3,4):
        yield from place(shed(i),23*i,26-8*abs(i))
