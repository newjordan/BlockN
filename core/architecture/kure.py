"""Kure arsenal study: twin inclined building berths, overhead bridge cranes. Y up."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .bonsho import rod
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


def tackle():
    """Square spindle secured outside both cheeks. Fixed bush under rotating drum."""
    for s in (-1,1):
        a,b = sorted((s*.32,s*.62))
        yield 'cheek',cut_stock([-.51,-.16,.16,.51],[11.45,11.84,12.16,15.1],
                                [a,b],lambda i,j,k: i!=1 or j!=1)
        a,b = sorted((s*.62,s*.78))
        yield 'cotter',block(-.075,.075,11.57,12.43,a,b)
    yield 'spindle',cut_stock([-.16,-.075,.075,.16],[11.84,12.16],
        [-.94,-.78,-.62,.62,.78,.94],lambda i,j,k: i!=1 or k not in (1,3))
    bush = trimesh.creation.annulus(.16,.3,.64,sections=32)
    xy = bush.vertices[:,:2]
    inner = np.linalg.norm(xy,axis=1)<.2
    xy[inner] *= .16/abs(xy[inner]).max(axis=1)[:,None]
    yield 'bush',bush.apply_translation([0,12,0])
    for z,r,w in ((0,1,.18),(-.19,1.16,.2),(.19,1.16,.2)):
        yield 'sheave',trimesh.creation.annulus(.31,r,w,sections=32).apply_translation([0,12,z])


def bridge():
    for x in (-9,9):
        for z in (-1,1):
            yield 'roller',rod([x-.32,14.55,z],[x+.32,14.55,z],.55)
        yield 'bogie',block(x-.48,x+.48,15.1,15.58,-1.65,1.65)
    yield 'carrier',block(-8.52,8.52,15.1,15.58,-1.65,1.65)
    for z in (-1.3,1.3):
        yield 'chord',block(-9.48,9.48,17.3,17.65,z-.17,z+.17)
        for i in range(18):
            yield 'web',rod([i-9,15.58+1.72*(i%2),z],[i-8,17.3-1.72*(i%2),z],.13)
    for x in (-4,4):
        for role,m in tackle():
            yield role,m.apply_translation([x,0,0])
        for s in (-1,1):
            yield 'rope',rod([x+s*1.07,9,0],[x+s*1.07,12,0],.07)
        for i in range(16):
            yield 'rope',rod(*([x+1.07*cos(t*pi/16),12+1.07*sin(t*pi/16),0]
                               for t in (i,i+1)),.07)
        yield 'sling',block(x-1.25,x+1.25,8.7,9,-.26,.26)
    yield 'load',block(-6,6,8.1,8.7,-.35,.35)


def berth():
    def grade(x,z):
        return 1.8+z/30
    for j in range(-40,40):
        yield slope('sleeper',-6,6,j,j+.7,grade,.4)
        for x in (-5,0,5):
            m = block(x-.3,x+.3,0,1,j,j+.6)
            m.vertices[:,1] *= grade(x,m.vertices[:,2])
            yield 'crib',m
    for x in (-3,3):
        for z in range(-40,40,5):
            yield slope('way',x-.5,x+.5,z,z+5,lambda u,v:grade(u,v)+.4,.46)
    for j in range(-16,17):
        z = 2*j
        w = 6-.0038*z*z
        y = grade(0,z)+.86
        yield slope('skid',-4,4,z-.28,z+.28,lambda u,v:grade(u,v)+.86,.36)
        for s in (-1,1):
            yield 'rib',rod([0,y+.36,z],[s*w,y+3.8,z],.17)
    for j in range(-16,16):
        z = 2*j
        for x in (0,-1,1):
            def point(v):
                return [x*(6-.0038*v*v),grade(0,v)+(4.66 if x else 1.22),v]
            yield 'wale' if x else 'keel',rod(point(z),point(z+2),.2)
    for z in (-24,0,24):
        for role,m in bridge():
            yield role,m.apply_translation([0,0,z])


def shed():
    def pitch(u,v):
        return 28-.86*abs(u)+.018*u*u
    for s in (-1,1):
        x = 9*s
        yield 'runway',block(x-.45,x+.45,13,14,-35,35)
        for z in range(-35,36,5):
            yield 'queen',block(11.6*s-.35,11.6*s+.35,20,pitch(11.95,z),z-.28,z+.28)
            yield 'corbel',block(x-.6,x+.6,12.4,13,z-.46,z+.46)
            yield 'knee',rod([x,12.4,z],[11.7*s,9,z],.26)
            yield 'arm',block(min(x,12*s),max(x,12*s),12,12.4,z-.42,z+.42)
            a,b = sorted((0,12*s))
            for k in range(6):
                u = a+2*k
                yield slope('principal',u,u+2,z-.29,z+.29,pitch,.54)
                t = u+1
                yield 'king',block(t-.14,t+.14,20,pitch(t,z),z-.16,z+.16)
        for k in range(30):
            a,b = sorted((s*k*.4,s*(k+1)*.4))
            yield slope('purlin',a,b,-36,36,lambda u,v:pitch(u,v)+.54,.18)
            for j in range(144):
                z = j*.5-36
                yield slope('kawara',a,b,z,z+.5,lambda u,v:pitch(u,v)+.72,.13+.05*(j%2))
            for z in (-35,35):
                m = block(a,b,0,1,z-.12,z+.12)
                m.vertices[:,1] = 20+m.vertices[:,1]*(pitch(m.vertices[:,0],z)-19.46)
                yield 'barge' if k%4==0 else 'plaster',m
    yield 'ridge',block(-.32,.32,28.82,29.5,-36.6,36.6)
    for z in range(-35,36,5):
        yield 'tie',block(-12,12,19.2,20,z-.44,z+.44)


def members():
    yield 'ishi',block(-25,25,-1,0,-41,41)
    for x in (-12,12):
        for role,m in berth():
            yield role,m.apply_translation([x,0,0])
        for role,m in shed():
            yield role,m.apply_translation([x,0,0])
    for x in (-24,0,24):
        for z in range(-35,36,5):
            yield 'pad',block(x-.9,x+.9,0,.65,z-.9,z+.9)
            yield 'post',block(x-.54,x+.54,.65,18.5,z-.54,z+.54)
        yield 'plate',block(x-.6,x+.6,18.5,19.2,-35.6,35.6)
        for j in range(280):
            z = -35+.25*j
            if abs(z%5-2.5)>1.95:
                continue
            yield 'cedar',block(x-.12,x+.12,0,7,z,z+.25)
            yield 'renji',block(x-.09,x+.09,7,16,z,z+.07)
            yield 'plaster',block(x-.13,x+.13,16,18.5,z,z+.25)
