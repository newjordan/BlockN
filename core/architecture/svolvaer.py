"""Svolvær fleet þing: seven ship-shell vaults radiating from a heptagonal dais.
Speculative Norwegian timber design; metres, Y up, prow towards negative Z.
"""
from math import pi, tan
import numpy as np
from trimesh.transformations import rotation_matrix
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def keel():
    """Opposing double hooks: assemble vertically, then drive two transverse pins."""
    stations = [-20,-3,-2.1,-2,-1.9,-.6,.6,1.9,2,2.1,3,20]
    # Height of the prow piece in each interval, in cutting-grid rows.
    seam = [5,1,1,4,4,1,4,4,1,1,0]
    for prow in (True,False):
        def keep(i,j,k):
            return ((j<seam[k])==prow and not (j==2 and k in (2,3,7,8)))
        yield ('prow' if prow else 'stern'),cut_stock([-.5,.5],
            [28,28.4,28.7,28.9,29.2,29.6],stations,keep)
    for z in (-2,2):
        yield 'pin',block(-.8,.8,28.7,28.9,z-.1,z+.1)


def beam(z):
    return 5+(-14-z)*.25


def skin(s,z,t,depth):
    # Parabolic sections flatten at the crown. Each narrow course has a raised lip.
    x = s*(.5+(beam(z)-.5)*(1-t))
    y = 10+18*(2*t-t*t)
    return solid(np.column_stack((x,y+depth,z)))


def nave():
    yield from place(keel(),0,-34)
    for z in range(-54,-13,4):
        w = beam(z)
        yield 'tie',block(-w,w,9.3,10,z-.35,z+.35)
        yield 'king',block(-.42,.42,10,28,z-.3,z+.3)
        for s in (-1,1):
            x = s*(w-.6)
            yield 'pad',block(x-.7,x+.7,-1,0,z-.7,z+.7)
            yield 'mast',block(x-.4,x+.4,0,9.3,z-.4,z+.4)
            yield 'knee',solid(np.column_stack((x-.22+.44*_U-s*3*_V,
                                               6+3.3*_V,z-.2+.4*_W)))
            u = _U if s<0 else 1-_U
            for j in range(16):
                yield 'rib',skin(s,z-.28+.56*_W,(j+u)/16,-.6+.6*_V)
            for t in (.25,.5,.75):
                a = s*(.5+(w-.5)*(1-t))
                yield 'web',block(a-.16,a+.16,10,9.4+18*t*(2-t),z-.18,z+.18)
    for s in (-1,1):
        u = _U if s<0 else 1-_U
        for i in range(44):
            z = -56+i+_W
            for j in range(48):
                yield ('pitch','fir','umber')[j%3],skin(s,z,(j+u)/48,.13*_V+.09*(1-u))
        for i in range(160):
            z = -54+(i+_W)/4
            x = s*(beam(z)+.08)+.16*(_U-.5)
            yield 'red',solid(np.column_stack((x,10*_V,z)))
        for i in range(60):
            a = (i+1-u)/4
            t = np.minimum(1,(15-a)/14.5)
            foot = 8 if i<24 else 0
            top = 10+18*t*(2-t)
            yield 'gable',solid(np.column_stack((s*a,foot+(top-foot)*_V,-54.6+.2*_W)))
            if i%3==0:
                yield 'gilt',solid(np.column_stack((s*a,9+(top-9)*_V,-54.7+.1*_W)))
    for i in range(160):
        z = -54+(i+_W)/4
        yield 'deck',solid(np.column_stack(((2*_U-1)*beam(z),-.3+.3*_V,z)))
    for i in range(18):
        t = (i+_V)/18
        z = -54-7*t+3*t**3
        yield 'crest',solid(np.column_stack((_U-.5,28+10*t,z-1.6+1.6*_W)))
    yield 'gilt',block(-.65,.65,38,39,-61,-57.8)


def council():
    slope = tan(pi/7)
    for i in range(56):
        r = 14-.24*(i+_W)
        yield 'deck',solid(np.column_stack((r*slope*(2*_U-1),-.3+.3*_V,-r)))
    for x in (-4,4):
        yield 'pillar',block(x-.45,x+.45,0,31.4,-10.45,-9.55)
    yield 'lintel',block(-4.85,4.85,30.4,31.4,-10.5,-9.5)
    for a in (-.38,0,.38):
        for j in range(24):
            t = (j+_W)/24
            r = 13-12.44*t
            yield 'spar',solid(np.column_stack((a*r+.24*(_U-.5),
                30.3+18*t*t+.7*_V,-r)))
    for i in range(36):
        for j in range(24):
            t = (j+_W)/24
            r = 13-12.44*t
            yield 'copper',solid(np.column_stack((r*slope*((i+_U)/18-1),
                31+18*t*t+.21*_V,-r)))


def members():
    yield 'spire',block(-.56,.56,-1,53,-.56,.56)
    for i in range(7):
        turn = rotation_matrix(2*pi*i/7,[0,1,0])
        for stream in (nave,council):
            for role,m in stream():
                yield role,m.apply_transform(turn)
