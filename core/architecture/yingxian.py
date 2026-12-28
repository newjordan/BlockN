"""Yingxian-inspired timber tower study, five open levels and four dark ones."""
from math import pi
import numpy as np
import trimesh
from .kigumi import block, wedged_bent, _V, _W
from .yumedono import sector, drum, frame, roof


def cluster(x):
    # Three advancing dou/gong courses. Opposite housings at every crossing:
    # the continuous radial arm takes the lower half, the crossarm the upper.
    for j in range(3):
        h, z = 5+.6*j, -10-.6*j
        yield 'dou', block(x-.25,x+.25,h,h+.24,z-.25,z+.25)
        yield 'ang', block(x-.15,x+.15,h+.24,h+.42,z-.88,z+.42)
        yield 'gong', block(x-.92,x+.92,h+.42,h+.6,z-.15,z+.15)
        for a,b in [(-.88,-.15),(.15,.42)]:
            yield 'cheek', block(x-.15,x+.15,h+.42,h+.6,z+a,z+b)
        for s in (-1,1):
            a,b = sorted((s*.15,s*.92))
            yield 'wing', block(x+a,x+b,h+.24,h+.42,z-.15,z+.15)
            yield 'ear', block(x+s*.72-.15,x+s*.72+.15,h+.6,h+.84 if j<2 else h+.96,z-.15,z+.15)
            if j<2:
                yield 'returnarm',block(x+s*.72-.12,x+s*.72+.12,h+.84,h+1.02,z-.45,z+.15)


def dark_storey():
    for r,w in [(4,.95),(10,2.6)]:
        yield from wedged_bent(w,-r,0,5)
        for x in (-w,w):
            if r==10:
                yield from cluster(x)
            else:
                yield 'capital', block(x-.21,x+.21,5,6.8,-r-.22,-r+.22)
            yield 'shortpost',block(x-.2,x+.2,7.2,9.36,-r-.2,-r+.2)
        for s in (-1,1):
            # Offset planes prevent the two diagonals cutting through each other.
            z = -r+s*.095
            m = block(-w+.2,-w+.4,7.2,9.36,z-.095,z+.095)
            m.vertices[:,0] += (w*2-.6)*(_V if s>0 else 1-_V)
            yield 'brace',m
        yield 'ring',sector(r-.25,r+.25,6.8,7.2)
        yield 'sill',sector(r-.25,r+.25,9.36,9.7)
    yield 'eaveplate',sector(11.55,12.05,6.8,7.2)
    # Seat the outer ring and transfer the rear ends back to the post line.
    for x in (-2.6,2.6):
        yield 'bearer',block(x-.16,x+.16,6.8,7.2,-11.55,-10.25)
        yield 'heel',block(x-.17,x+.17,5.6,6.8,-10.18,-9.82)
        yield 'prop',block(x-.14,x+.14,7.2,9.45,-11.99,-11.71)
    for i in range(7):
        u = (i-3)*.3
        yield 'joist',sector(.6,11.55,9.7,9.9,u-.04,u+.04)
    for j in range(44):
        yield 'board',sector(.6+.25*j,.85+.25*j,9.9,10)
    yield 'core',sector(.12,.6,9.7,10)


def skirt(level):
    edge = 16.2-.55*level
    seat = sector(11.65,12.05,9.45,9.9)
    seat.vertices[:,1] -= .4*_V*(1-_W)
    yield 'purlin',seat
    for a,b,h,k in [(11.6,13,9.95,8.55),(13,edge,8.55,7.54)]:
        for i in range(36):
            u = (i-18)/18
            m = sector(a,b,0,.21,u+.012,u+.043)
            m.vertices[:,1] += h+(k-h)*(1-_W)
            yield 'taruki',m
            for j in range(4):
                m = sector(a+(b-a)*j/4,a+(b-a)*(j+1)/4,.21,.34,u,u+1/18)
                m.vertices[:,1] += h+(k-h)*(j+1-_W)/4
                yield 'kawara',m
        m = sector(a,b,.34,.57,-1,-.966)
        m.vertices[:,1] += h+(k-h)*(1-_W)
        yield 'hip',m
    yield 'fascia',sector(edge,edge+.12,7.45,7.88)


def bay(side):
    for level in range(5):
        y = 2+10*level
        if level:
            for h in (.25,1.04):
                yield 'rail',sector(11.32,11.48,y+h,y+h+.12)
            for i in range(28):
                u = i/14-1
                yield 'baluster',sector(11.35,11.45,y,y+1.04,u,u+.018)
        if level==4:
            for role,m in frame():
                yield role,m.apply_translation([0,y-.7,0])
            for role,m in roof():
                yield role,m.apply_translation([0,y-.7,0])
        else:
            for stream in (dark_storey(),skirt(level)):
                for role,m in stream:
                    yield role,m.apply_translation([0,y,0])
        for s in (-1,1):
            a,b = sorted((s*2.8,s*4.04))
            yield 'plaster',block(a,b,y,y+4.35,-10,-9.86)
        if side%2:
            for x in np.linspace(-2.32,2.32,21):
                yield 'renji',block(x-.04,x+.04,y,y+4.35,-10.06,-9.94)
            for h in (.5,2,3.8):
                yield 'rail',block(-2.4,2.4,y+h,y+h+.12,-9.94,-9.82)
        elif not level:
            for j in range(10):
                yield 'step',block(-2.4,2.4,0,2-.2*j,-14.4-.4*j,-14-.4*j)


def members():
    for i in range(4):
        yield 'ishi',drum(14,i*.5,i*.5+.5)
    for i in range(8):
        rot = trimesh.transformations.rotation_matrix(i*pi/4,[0,1,0])
        for role,m in bay(i):
            yield role,m.apply_transform(rot)
    yield 'crown',drum(1,56.9,57.6)
    yield 'spire',drum(.18,57.6,65.6)
    for i in range(11):
        yield 'gold',sector_finial(1.15-.07*i,57.6+.65*i)
    yield 'gold',trimesh.creation.icosphere(2,.52).apply_translation([0,66.12,0])


def sector_finial(r,h):
    return trimesh.creation.annulus(.18,r,height=.19,sections=32).apply_transform(
        trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,h+.095,0])
