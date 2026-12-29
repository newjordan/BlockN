"""Awa Odori — speculative zigzag grandstands, hinoki flip benches. Y up, metres."""
import numpy as np
import trimesh
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock, brace


def bored(a,b,fixed):
    # Subdivide the centre square into quadrants; pull its corners onto the journal.
    ys = [-.39 if fixed else -.085,-.04,0,.04,.085]
    if fixed:
        ys = ys[:-1]+[.17,.23,.27]
    m = cut_stock([a,b],ys,[-.105,-.04,0,.04,.17,.23,.27 if fixed else .8],
                  lambda i,j,k: not (j in (1,2) and k in (1,2,4) or
                                     fixed and j==4 and k in (1,2)))
    # Vertical keyway is 80 mm wide; horizontal keyway needs the same section
    # after rotation (60 radial x 80 tangential).
    v = m.vertices
    corner = np.all(np.isclose(abs(v[:,1:]),.04),axis=1)
    v[corner,1:] /= np.sqrt(2)
    return m


def fold(angle):
    return trimesh.transformations.rotation_matrix(-angle,[1,0,0])


def bracket(angle=0, locked=True):
    if not 0<=angle<=np.pi/2 or locked and angle not in (0,np.pi/2):
        raise ValueError('withdraw key before folding')
    for x in (-.15,.065):
        yield 'cheek',bored(x,x+.085,True)
    yield 'arm',bored(-.065,.065,False).apply_transform(fold(angle))
    yield 'pivot',trimesh.creation.cylinder(.036,.38,sections=8).apply_transform(
        trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    if locked:
        yield 'kusabi',block(-.22,.22,-.04,.04,.17,.23).apply_transform(fold(angle))


def bench(angle):
    for x in (-.88,.88):
        for role,m in bracket(angle):
            yield role,m.apply_translation([x,0,0])
    for z in (.39,.53,.67):
        yield 'seat',block(-1.28,1.28,.085,.135,z,z+.13).apply_transform(fold(angle))


def canopy(h):
    for x in range(-10,11,5):
        for s in (-1,1):
            z = s*10
            yield 'ishi',block(x-.7,x+.7,0,.5,z-.7,z+.7)
            yield 'hashira',block(x-.42,x+.42,.5,h,z-.42,z+.42)
            yield from mitesaki(x,h,z,s)
            for d in (-1,1):
                yield 'knee',brace(x,h-2.8,z,d*2,2.2)
        yield 'tie',block(x-.23,x+.23,h+1.8,h+2.24,-12.8,12.8)
        for z in range(-9,10,3):
            t = 1-abs(z)/13
            if abs(x)>13.6-13*t:
                continue
            top = h+2.66+6*(.48*t+.52*t*t)
            yield 'king',block(x-.16,x+.16,h+2.24,top,z-.18,z+.18)
            if x==0:
                yield 'purlin',block(-13.6+13*t,13.6-13*t,top,top+.18,z-.14,z+.14)
    for s in (-1,1):
        z = s*10
        yield 'nuki',block(-11,11,h-.6,h-.15,z-.2,z+.2)
        for i in range(-15,16):
            x = .76*i
            yield 'cord',block(x-.03,x+.03,h-1.25,h-.15,z-.03,z+.03)
            yield 'paper' if i%3 else 'red',block(x-.29,x+.29,h-2.16,h-1.25,z-.29,z+.29)
            yield 'cap',block(x-.22,x+.22,h-2.3,h-2.16,z-.22,z+.22)
    yield from sori(13.6,13.1,13,6,h+3,11)
    yield 'ridge',block(-2,2,h+9,h+9.48,-.22,.22)


def tribune(h):
    yield from canopy(h)
    benches = [list(bench(a)) for a in (0,np.pi/2)]
    for j in range(14):
        z,y = 8.4-1.3*j,1.2+.6*j
        for x in range(-8,9,4):
            yield 'ishi',block(x-.47,x+.47,0,.28,z-.47,z+.47)
            yield 'post',block(x-.21,x+.21,.28,y-.5,z-.21,z+.21)
            if j>1:
                for d in (-1,1):
                    yield 'knee',brace(x,y-1.68,z,d*1.45,1.18)
        yield 'beam',block(-9.6,9.6,y-.5,y-.18,z-.32,z+.32)
        for k in range(5):
            a = z-.65+k*.26
            yield 'board',block(-9.6,9.6,y-.18,y,a,a+.26)
        for i in range(-3,3):
            for role,m in benches[(j+i)%5==0]:
                yield role,m.copy().apply_translation([(i+.5)*2.7,y+.39,z-.42])
        for s in (-1,1):
            for k in range(1,3):
                a = z-.65+.43*(2-k)
                yield 'tread',block(9*s-.58,9*s+.58,y,y+.2*k,a,a+.43)
    for k in range(6):
        a = 9.05+.36*k
        for x in (-7.5,7.5):
            yield 'tread',block(x-1.65,x+1.65,0,1.2-.2*k,a,a+.36)


def members():
    for i in range(-3,4):
        offset = [29*i,0,12*(-1)**i]
        for role,m in tribune(24-3*abs(i)):
            yield role,m.apply_translation(offset)
        if i%2:
            for k in range(69):
                a = -.79+.36*k
                yield "dance",block(29*i-9.2,29*i+9.2,0,.18,a,a+.355)
        for j in range(90):
            z = 24+j*.32
            yield 'dance',block(29*i-14.5,29*i+14.5,0,.18,z,z+.315)
