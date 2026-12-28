"""Open festival theatre study. Three changes of scenery, one 24 m turntable, Y up."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, sori, mitesaki
from .mawari import turn
from .hakama_shoro import rod


def cradle(spin=0):
    """Local +Z is outboard. Conical tread radius tracks distance from stage axis."""
    yield 'sole',block(-.55,.55,0,.24,-.96,.96)
    for s in (-1,1):
        cheek = trimesh.creation.annulus(.14,.48,.36,sections=64)
        xy = cheek.vertices[:,:2]
        rim = np.linalg.norm(xy,axis=1)>.3
        xy[rim] *= [.48,.76]/np.abs(xy[rim]).max(axis=1)[:,None]
        xy[rim,1] *= np.where(xy[rim,1]>0,.46,1)
        yield 'fork',cheek.apply_translation([0,1,s*.68])
    yield 'pin',trimesh.creation.cylinder(.14,2,sections=64).apply_translation([0,1,0])
    cone = trimesh.creation.annulus(.144,.6,.96,sections=64)
    v = cone.vertices
    rim = np.linalg.norm(v[:,:2],axis=1)>.3
    v[rim,:2] *= 1+v[rim,2:]/10
    cone.apply_transform(trimesh.transformations.rotation_matrix(spin,[0,0,1]))
    yield 'cone',cone.apply_translation([0,1,0])


def sector(i,a,b,y,h,track=False):
    m = block(0,1,y,h,0,1)
    for v in m.vertices:
        t = (i+v[0])*pi/96
        r = a+(b-a)*v[2]
        v[0],v[2] = r*sin(t),r*cos(t)
        if track and v[1]==y:
            v[1] += .06*(r-10)
    return m


def scene(k):
    """Three radial backdrops: snow cone, green breakers and a red sun."""
    for i in range(40):
        z = .24+i*.28
        u = (i-20)/20
        yield 'batten',block(-.1,.1,4,12.4,z,z+.28)
        for j in range(30):
            h = j/30
            dye = 'indigo'
            if k==0 and h<.85-abs(u)*.94:
                dye = 'snow' if h>.59+.045*sin(i*3) else 'blue'
            elif k==1 and h<.43+.17*sin(i*.42):
                dye = 'snow' if h>.36+.17*sin(i*.42) else 'green'
            elif k==2:
                dye = 'sun' if (i-20)**2+(j-15)**2<120 else 'paper'
            yield dye,block(.1,.14,4+j*.28,4.28+j*.28,z,z+.28)
            yield dye,block(-.14,-.1,4+j*.28,4.28+j*.28,z,z+.28)
    yield 'edge',block(-.16,.16,12.4,12.62,.24,11.44)
    for z in (1,10):
        yield 'stay',rod([-.1,8,z],[-1.4,4,z],.12)


def rotor():
    yield 'boss',trimesh.creation.cylinder(1.2,sections=192,segment=[[0,1.9,0],[0,4,0]])
    for i in range(192):
        yield 'race',sector(i,9.4,10.6,1.6,1.9,True)
        for j in range(9):
            yield 'board',sector(i,1.2+j*1.2,2.4+j*1.2,3.8,4)
    for i in range(24):
        def frame():
            for y in (1.9,3.52):
                yield 'chord',block(-.14,.14,y,y+.28,1.2,11.94)
            for j in range(7):
                z = 1.2+1.75*j
                yield 'strut',block(-.12,.12,2.18,3.52,z,z+.24)
                if j<6:
                    diag = block(-.11,.11,2.18,2.41,z+.24,z+1.75)
                    v = diag.vertices
                    t = (v[:,2]-z-.24)/1.51
                    v[:,1] += 1.11*(t if j%2 else 1-t)
                    yield 'web',diag
        yield from turn(frame(),i*pi/12)
    for k in range(3):
        yield from turn(scene(k),k*2*pi/3)


def stand():
    for z in range(-18,19,3):
        for x in (-4,4):
            yield 'ishi',block(x-.6,x+.6,0,.5,z-.6,z+.6)
            yield 'pillar',block(x-.31,x+.31,.5,17,z-.31,z+.31)
            yield from place(mitesaki(0,17,0,1),x,z,1 if x<0 else 3)
        for y in (4,10,16):
            yield 'beam',block(-5,5,y-.65,y-.2,z-.18,z+.18)
            if y<16:
                for j in range(5):
                    x = -3+j*1.4
                    yield 'seat',block(x,x+.25,y,y+.4+j*.42,z-.12,z+.12)
    for y in (4,10):
        for j in range(5):
            x = -3+j*1.4
            h = y+.4+j*.42
            yield 'bench',block(x-.28,x+.53,h,h+.15,-18,18)
        for j in range(144):
            z = j/4-18
            yield 'board',block(-5,5,y-.2,y,z,z+.25)
            yield 'picket',block(-5,-4.87,y,y+1,z,z+.1)
        yield 'rail',block(-5.1,-4.77,y+1,y+1.2,-18,18)
    for x in (-5.2,5.2):
        yield 'plate',block(x-.24,x+.24,18.8,19.55,-19,19)
        for j in range(48):
            z = j*.75-17.6
            yield 'cord',rod([x,17.8,z],[x,18.8,z],.04)
            yield ('sun' if j%2 else 'paper'),rod([x,17,z],[x,17.8,z],.32)
    yield from sori(7,21,6.8,6,18.8,12)
    yield 'ridge',block(-.3,.3,24.8,25.4,-14.6,14.6)


def members(angle=pi/8):
    yield 'court',block(-31,31,-.6,0,-26,26)
    yield 'pivot',rod([0,0,0],[0,1.9,0],1)
    for i in range(24):
        yield from turn(place(cradle(-angle/.06),0,10),i*pi/12)
    yield from turn(rotor(),angle)
    for s in (-1,1):
        yield from place(stand(),21*s,0,0 if s>0 else 2)
        for j in range(20):
            z = 12.1+j*.45
            yield 'tread',block(-3,3,0,4-j*.2,*sorted((s*z,s*(z+.45))))
        for x in (-10,10):
            for a in (-2,2):
                for b in (-2,2):
                    yield 'pillar',block(x+a-.22,x+a+.22,0,14,18*s+b-.22,18*s+b+.22)
            yield 'mast',rod([x,0,18*s],[x,17,18*s],.24)
            for y in (6,10,14):
                yield from place(sori(4,4,3.8,3,y,7),x,18*s)
                yield 'ridge',block(x-.3,x+.3,y+3,y+3.5,18*s-.3,18*s+.3)
                for b in (-2,2):
                    yield 'beam',block(x-3,x+3,y-.4,y,18*s+b-.2,18*s+b+.2)
                yield 'deck',block(x-3,x+3,y,y+.25,18*s-3,18*s+3)
