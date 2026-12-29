"""Matsushima Akari — imagined tidal moon walk, folding washi lights. Metres Y up."""
from math import pi
from trimesh.creation import annulus
from trimesh.transformations import rotation_matrix
from .awa_fusuma import pavilion
from .bonsho import rod
from .garan import place
from .nagahama import roof
from .woolhall import block, cut_stock

PIVOTS = [(x,0,z) for x in (*range(-44,-13,5),*range(11,42,5)) for z in (-4,4)]
ELBOW = (2,0,.22)


def shoe():
    """Square pintle foot locked across the sill by a removable drift."""
    x = [-.8,-.15,-.05,.05,.15,.48]
    y = [0,.16,.26,.42]
    z = [-.36,-.15,.15,.36]
    yield 'shoe',cut_stock(x,y,z,lambda i,j,k:not (k==1 and 1<=i<=3 or i==2 and j==1))
    yield 'foot',cut_stock(x[1:-1],y+[.56],z[1:-1],lambda i,j,k:i!=1 or j!=1)
    yield 'drift',block(-.05,.05,.16,.26,-.49,.49)
    yield 'pintle',rod((0,.56,0),(0,4.7,0),.085)


def eye(x,y,z):
    return annulus(.09,.14,.24).apply_transform(rotation_matrix(pi/2,[1,0,0])).apply_translation([x,y,z])


def light(x):
    for a in (x+.17,x+1.73):
        yield 'stile',block(a,a+.1,.64,4.6,-.08,.08)
    for j in range(9):
        y = .64+j*.48
        yield 'rail',block(x+.27,x+1.73,y,y+.12,-.07,.07)
        if j<8:
            for i in range(6):
                a = x+.27+i*.24
                lit = (i-2.5)**2+(j-3.5)**2<6
                yield 'moon' if lit else 'amber',block(a,a+.22,y+.12,y+.48,-.018,.018)
                yield 'kumiko',block(a+.22,a+.24,y+.12,y+.48,-.04,.04)
    yield 'kumiko',block(x+1.71,x+1.73,.64,4.6,-.04,.04)


def folding():
    yield from shoe()
    yield 'rooteye',eye(0,.68,0)
    yield 'eye',eye(0,4.4,0)
    yield 'elbow',rod((2,.7,.22),(2,4.55,.22),.085)
    for y in (.68,4.4):
        yield 'lug',block(.13,.17,y-.06,y+.06,-.05,.05)
    for y in (.9,4.34):
        yield 'eye',eye(2,y,.22)
        yield 'lug',rod((1.8,y,.05),(1.91,y,.14),.05)
    yield from light(0)
    yield 'returneye',eye(2,1.2,.22)
    yield 'eye',eye(2,4.04,.22)
    for y in (1.2,4.04):
        yield 'lug',rod((2.2,y,.05),(2.09,y,.14),.05)
    yield from light(2)


def screens():
    kit = list(folding())
    for p in PIVOTS:
        for r,m in kit:
            yield r,m.copy().apply_translation(p)


def members():
    yield 'sea',block(-51,51,-3.4,-2.9,-16,16)
    for i in range(-46,46):
        w = 13 if abs(i+.5)<11 else 5
        for j in range(-2*w,2*w):
            yield 'board',block(i,i+1,-.28,0,j*.5,j*.5+.5)
    for z in range(-12,13,2):
        length = 46 if abs(z)<=4 else 11
        yield "stringer",block(-length,length,-.58,-.28,z-.15,z+.15)
    for x in range(-45,46,5):
        w = 12 if abs(x)<=10 else 4
        yield 'tie',block(x-.32,x+.32,-.94,-.28,-w-1,w+1)
        for z in range(-w,w+1,4):
            yield 'pile',rod((x,-3.8,z),(x,-.94,z),.39)
            for s in (-1,1):
                if abs(z+s*1.7)<w:
                    yield 'brace',rod((x,-2.6,z),(x,-.94,z+s*1.7),.18)
    for c in (-27.5,27.5):
        yield from place(roof(6,17.5,6.3,3,28,70),c,0,1)
        for z in (-4,4):
            yield 'red',block(c-17.5,c+17.5,4.7,5.16,z-.26,z+.26)
        for i in range(8):
            x = c-17+i*5-(.8 if i==7 else 0)
            yield 'beam',block(x-.22,x+.22,5.56,6,-5,5)
            for z in (-4,4):
                yield 'red',block(x-.22,x+.22,.42 if i<7 else 0,4.7,z-.22,z+.22)
                yield 'gold',block(x-.55,x+.55,5.16,5.56,z-.6,z+.6)
            for z in range(-5,6):
                yield 'strut',block(x-.11,x+.11,6,6.02+3*(1-abs(z)/6)**1.55+.6*((x-c)/17.5)**8,z-.1,z+.1)
    yield from pavilion(11,13,10,6,44)
    yield from pavilion(9,11,17,6,36,True)
    for x in range(-8,9,2):
        for z in range(-8,10,2):
            yield 'tatami',block(x-.98,x+.98,0,.1,z,z+1.97)
    for x in range(-7,8,2):
        for z in (-9,9):
            yield 'cord',rod((x,7,z),(x,10,z),.04)
            yield 'moon',rod((x,5.5,z),(x,7,z),.63)
    yield from screens()
