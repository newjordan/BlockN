"""Kōchi Naruko — speculative Yosakoi percussion avenue. Metres, Y up."""
import numpy as np
import trimesh
from . import renritsu
from .hikone_kaidan import journal
from .kigumi import block

SITES = [(20+8*i,13-.12*i*i,-35+.45*i*i) for i in range(-6,7)]
LANES = (-1.6,0,1.6)


def fork(r=.15):
    # Integral head at left, slipped retaining ring at right.
    yield 'axle',trimesh.creation.revolve([(0,-2.81),(.28,-2.81),(.28,-2.58),
        (r,-2.58),(r,2.85),(0,2.85)],sections=48).apply_transform(
            trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    yield 'ring',journal(2.58,2.79,r,.27)
    for x in (-2.4,-.8,.8,2.4):
        yield 'ear',journal(x-.18,x+.18,r,.36)


def tongue(side,lane,r=.15):
    eye = journal(-.60,.60,r+.008,.29)
    eye.vertices[:,1] = np.maximum(eye.vertices[:,1],-.25)
    yield 'eye',eye
    yield ('ink','gold','ink')[lane],block(-.57,.57,-6,-.25,-.16,.16)
    for y in (-1,-1.3,-4.8,-5.1):
        yield 'scarlet',block(-.57,.57,y,y+.14,side*.18-.02,side*.18+.02)
    yield 'hammer',block(-.59,.59,-6.25,-6,-.36,.36)
    for j in range(13):
        w = .49-.063*abs(j-6)
        z = side*.195
        yield 'snow' if lane!=1 else 'ink',block(-w,w,-4+.16*j,-3.85+.16*j,z-.035,z+.035)


def groups():
    for i,(x,y,z) in enumerate(SITES):
        for s in (-1,1):
            for k,u in enumerate(LANES):
                yield i,s,k,(x+u,y,z+s*.76)


def moving():
    for _,s,k,p in groups():
        for role,m in tongue(s,k):
            yield role,m.apply_translation(p)


def members():
    yield from renritsu.members()
    yield 'street',block(-34,74,-.36,0,-44,-8)
    for x,h,z in SITES:
        yield 'ishi',block(x-1.55,x+1.55,0,.58,z-1.5,z+1.5)
        yield 'ink',block(x-.74,x+.74,.58,h-6.6,z-.4,z+.4)
        for j in range(9):
            y = .68+j*.24
            yield 'gold',block(x-.76,x+.76,y,y+.09,z-.43,z+.43)
        for j in range(11):
            u = x+(j-5)*.5
            yield 'scarlet',block(u-.25,u+.25,h-6.6,h+1.35,z-.4,z+.4)
        for s in (-1,1):
            for role,m in fork():
                yield role,m.apply_translation([x,h,z+s*.76])
        for j in range(5):
            y = h+1.35+j*.19
            w = 3.3-.43*j
            yield 'gold' if j==0 else 'ink',block(x-w,x+w,y,y+.19,z-.68,z+.68)
    yield from moving()
