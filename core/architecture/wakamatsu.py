"""Wakamatsu festival fantasia: five octagonal choirs around a spiral stair. Y up."""
from math import pi, tan
import numpy as np
import trimesh
from .kigumi import _U, _V, _W, block, solid, tokyo
from .woolhall import cut_stock, brace

K = tan(pi/8)


def clamp():
    """Right trunnion. Drop into open jaw, drive sloped keeper from +Z."""
    jaw = cut_stock([-.32,-.12,.12,.32],[-1.92,-.11,.11,.44,.72],
                    [-.55,-.2,.2,.55],lambda i,j,k: not (
                        (k==1 and j>0) or (i==1 and j==2)))
    key = block(-.12,.12,.11,.44,-.78,.78)
    for m in (jaw,key):
        _,y,z = m.vertices.T
        mask = y==.44
        y[mask] += .15*z[mask]
    yield 'jaw',jaw
    yield 'axle',block(-.6,.52,-.11,.11,-.2,.2)
    yield 'keeper',key


def choir():
    for s in (-1,1):
        for role,m in clamp():
            if s<0:
                m.apply_transform(trimesh.transformations.rotation_matrix(pi,[0,1,0]))
            yield role,m.apply_translation([1.8*s,1.92,0])
        yield 'hide',trimesh.creation.cylinder(1.2,.08,sections=32).apply_translation([0,1.92,.94*s])
        yield 'rim',trimesh.creation.annulus(1.2,1.3,.12,sections=32).apply_translation([0,1.92,.92*s])
    # Polygonal barrel with a flat bearing stave at each side.
    for i in range(32):
        t = tan(pi/32)
        x = 1.07+.13*_U
        m = solid(np.column_stack((x,(2*_V-1)*x*t,1.8*_W-.9)))
        rot = trimesh.transformations.rotation_matrix(i*pi/16,[0,0,1])
        yield 'lacquer',m.apply_transform(rot).apply_translation([0,1.92,0])
        for s in (-1,1):
            stud = block(1.21,1.29,-.04,.04,.92*s-.09,.92*s+.09)
            yield 'gilt',stud.apply_transform(rot).apply_translation([0,1.92,0])


def strip(a,b,i,n,y,h,pitch=0,lift=0):
    q = 2*(i+_U)/n-1
    r = a+(b-a)*_W
    return solid(np.column_stack((q*K*r,y+h*_V+pitch*_W+lift*q**8,r)))


def bay(level):
    r = 11-.6*level
    for i in range(28):
        yield 'board',strip(4,r,i,28,-.16,.16)
    for d in (4.45,7.8):
        yield 'ring',strip(d-.22,d+.22,0,1,-.56,.4)
        x = K*d-.36
        head = 4.1 if level==4 and d>7 else 5.44
        yield 'hashira',block(x-.23,x+.23,0,head,d-.23,d+.23)
        for s in (-1,1):
            yield 'knee',brace(x,head-1.44,d,s*1.24,1.44)
        if level==0:
            yield 'ishi',block(x-.48,x+.48,-1,-.56,d-.48,d+.48)
    for i in range(7):
        yield 'joist',strip(4,r,i*5+2,35,-.36,.2)
    if level<4:
        for j in range(5):
            y = (j+1)*.15
            yield 'tread',strip(.7,4,j,5,y-.15,.15)
            yield 'spoke',strip(.7,4,2*j,10,y-.34,.19)
    for role,m in choir():
        yield role,m.apply_translation([0,0,6.65])
    for i in range(22):
        x = (2*(i+.5)/22-1)*K*(r-.16)
        yield 'spindle',block(x-.04,x+.04,0,1,r-.2,r-.12)
    for y in (.24,1):
        yield 'rail',strip(r-.25,r-.07,0,1,y,.11)
    for x in (-2,0,2):
        yield from tokyo(x,4.1,7.8,1)
    yield 'nuki',strip(7.6,8,0,1,3.86,.24)
    top = level==4
    inner = .52 if top else 8.2
    rows = 24 if top else 11
    for i in range(32):
        for j in range(rows):
            def profile(k):
                t = k/rows
                return inner+(r+1.6-inner)*t,4+1.38*(1-t)**1.65 if not top else 4+3.2*(1-t)+4.8*(1-t)**2
            a,y = profile(j)
            b,end = profile(j+1)
            yield 'kawara',strip(a,b,i,32,y,.13,end-y,.52)
            if i%4==1:
                yield 'taruki',strip(a,b,i,32,y-.21,.21,end-y,.52)
        yield 'fascia',strip(r+1.6,r+1.72,i,32,3.72,.39,0,.52)


def members():
    yield 'ishi',block(-15,15,-1.4,-1,-15,15)
    yield 'shinbashira',trimesh.creation.cylinder(.78,39,sections=32).apply_transform(
        trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,18.5,0])
    for j in range(9):
        yield 'gilt',trimesh.creation.cylinder(1.6-.125*j,.18,sections=32).apply_transform(
            trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,36.7+.38*j,0])
    yield 'spire',block(-.32,.32,37,41,-.32,.32)
    for level in range(5):
        stock = list(bay(level))
        for side in range(8):
            rot = trimesh.transformations.rotation_matrix(pi*side/4,[0,1,0])
            for role,m in stock:
                rise = .75*side if role in ('tread','spoke') else 0
                yield role,m.copy().apply_transform(rot).apply_translation([0,6*level+rise,0])
