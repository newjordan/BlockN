"""Uji-inspired night fishing palace. Interpretive swivel braziers, metres Y up."""
from math import cos, pi, sin
import numpy as np
from trimesh.transformations import rotation_matrix
from .aveiro import eye
from .chichibu import roundwood
from .garan import place
from .kigumi import block, wedged_bent, tokyo
from .onbashira import canopy
from .stave import _round_stock as rod


def swivel(angle):
    """Horizontal bifurcated prow with vertical pintle and swinging lantern arm."""
    if not -pi/3 <= angle <= pi/3:
        raise ValueError('outside prow sector')
    up = rotation_matrix(-pi/2,[1,0,0])
    for s in (-1,1):
        y = s*.38
        yield 'fork',eye(y,.24,.14).apply_transform(up)
        yield 'tail',block(-.5,.5,y-.12,y+.12,.5,1.45)
        yield 'capnut',roundwood(.23,.1,0,s*.55-.05,0)
    yield 'pintle',rod((0,-.5,0),(0,.5,0),.14)
    yield 'washer',roundwood(.34,.06,0,-.26,0,.155)
    turn = rotation_matrix(angle,[0,1,0])
    yield 'boss',eye(0,.4,.16).apply_transform(turn@up)
    yield 'jib',block(-.16,.16,-.2,.2,-3.2,-.5).apply_transform(turn)
    x,z = -3*sin(angle),-3*cos(angle)
    yield 'chain',roundwood(.035,.62,x,-.82,z)
    for i in range(16):
        a = i*pi/8
        u,v = cos(a),sin(a)
        rim = x+.63*u,-1.29,z+.63*v
        if i%4==0:
            yield 'sling',rod((x,-.82,z),rim,.026)
        yield 'cage',rod(rim,(x+.34*u,-2.12,z+.34*v),.032)
        if i%2==0:
            yield 'ember',rod((x+.22*u,-2.08,z+.22*v),(x+.34*u,-1.1+.17*sin(3*a),z+.34*v),.105)
    yield 'hoop',roundwood(.68,.09,x,-1.34,z,.58)
    yield 'pan',roundwood(.39,.09,x,-2.21,z)


def boat(angle):
    for role,m in swivel(angle):
        yield role,m.apply_translation([0,3,0])
    yield 'stem',block(-.5,.5,.6,3.5,1.45,1.85)
    for i in range(24):
        z = 1.45+i*.5
        def shape(m):
            u,y,v = m.vertices.T
            t = ((v-7.45)/6)**4
            u *= 1-.65*t
            y += .8*t
            return m
        yield 'sole',shape(block(-1.5,1.5,-.36,-.2,z,z+.5))
        for s in (-1,1):
            for j in range(5):
                plank = block(1.4,1.5,-.2+j*.22,.02+j*.22,z,z+.5)
                u,y,_ = plank.vertices.T
                u[:] = s*(u+.32*(y+.2))
                if s<0:
                    plank.invert()
                yield 'strake',shape(plank)
        if i%4==2:
            yield 'seat',shape(block(-1.62,1.62,.49,.6,z,z+.5))
    for z in (1.45,13.35):
        yield 'transom',shape(block(-1.4,1.4,-.2,.9,z,z+.1))


def hall(levels):
    for z in range(-8,9,4):
        for x in range(-9,10,3):
            yield 'pile',rod((x,-2,z),(x,1.3,z),.38)
        yield 'sleeper',block(-10,10,1.3,1.8,z-.34,z+.34)
    for k in range(levels):
        y = 2+5*k
        for i in range(-25,25):
            yield 'board',block(i*.4,i*.4+.399,y-.2,y,-9,9)
        for z in range(-8,9,4):
            yield from wedged_bent(9,z,y,y+4.35)
            yield 'beam',block(-10,10,y+4.35,y+4.8,z-.24,z+.24)
            for x in (-6,0,6):
                yield 'pillar',block(x-.24,x+.24,y,y+4.35,z-.24,z+.24)
        for s in (-1,1):
            for x in range(-9,10,3):
                if abs(x)!=9:
                    yield 'pillar',block(x-.19,x+.19,y,y+4.35,s*8-.19,s*8+.19)
                yield from tokyo(x,y+4.8,s*8,s)
            yield 'eave',block(-10,10,y+5.44,y+5.62,s*8.8-.18,s*8.8+.18)
            for i in range(-50,50):
                x = i*.2
                if s>0 or abs(x)>6:
                    yield 'renji',block(x,x+.07,y,y+4.35,s*7.5-.06,s*7.5+.06)
                if i%4==0:
                    yield 'rail',block(x,x+.09,y,y+1,s*8.8-.05,s*8.8+.05)
            yield 'vermilion',block(-10,10,y+1,y+1.15,s*8.8-.09,s*8.8+.09)
            if k+1<levels:
                yield 'skirt',block(-10,10,y+5.62,y+5.8,s*9.38-.48,s*9.38+.48)
    for x in range(-9,10,3):
        yield 'king',block(x-.2,x+.2,y+4.8,y+10.8,-.2,.2)
        for s in (-1,1):
            for j in range(8):
                def point(n):
                    t = .2+n*.1
                    return x,y+4.8+6*(.35*t+.65*t*t),s*11*(1-t)
                yield 'rake',rod(point(j),point(j+1),.14)
    yield from canopy(10.6,11,y+5,6)


def members():
    yield 'river',block(-60,60,-.16,0,-34,16)
    for i in range(-2,3):
        x = i*22
        yield from place(hall([5,3,2][abs(i)]),x,0)
        for j in (-1,0,1):
            yield from place(boat(.86*sin(2*i+j)),x+6*j,-25)
        if i<2:
            for h in range(min([5,3,2][abs(i)],[5,3,2][abs(i+1)])):
                yield 'bridge',block(x+10,x+12,1.8+5*h,2+5*h,-2,2)
    for i in range(-135,135):
        yield 'quay',block(i*.4,i*.4+.4,1.76,2,-11.5,-9)
        if i%10==0:
            yield 'pile',rod((i*.4,-2,-10.5),(i*.4,1.76,-10.5),.24)
