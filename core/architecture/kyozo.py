"""Kyōzō with an indexed, independently turning rinzō. Y up, dimensions in m."""
from math import pi
import numpy as np
import trimesh
from .kigumi import block, solid, mitesaki, sori, wedged_bent
from .yumedono import sector, drum


def turn(stream, angle):
    rot = trimesh.transformations.rotation_matrix(angle, [0,1,0])
    for role,m in stream:
        yield role,m.apply_transform(rot)


def cabinet_face():
    for y in (1.5,6.15):
        yield 'spoke', sector(.36,3.75,y,y+.26,-.33,.33)
        yield 'rim', sector(3.75,4.55,y,y+.26)
    yield 'back', sector(3.75,3.85,1.76,6.15)
    for i in range(10):
        y = 1.76+i*.48
        yield 'shelf', sector(3.85,4.55,y,y+.07)
        if i==9:
            break
        for j in range(6):
            u = j/3-1
            yield 'stile', sector(3.85,4.55,y+.07,y+.48,u,u+.026)
            yield 'drawer', sector(3.86,4.54,y+.08,y+.47,u+.032,u+.328)
            yield 'label', sector(4.54,4.56,y+.16,y+.39,u+.108,u+.252)
            yield 'pull', sector(4.56,4.64,y+.22,y+.30,u+.15,u+.21)
    yield 'handle',sector(4.55,5.46,1.55,1.7,-.05,.05)


def rotor(angle=0):
    yield from turn([('axle', drum(.36,1.18,6.92))],angle)
    for i in range(8):
        yield from turn(cabinet_face(),angle+i*pi/4)


def bearings():
    yield 'thrust', drum(.78,1,1.18)
    for y in (1.18,6.48):
        for i in range(8):
            yield from turn([('socket',sector(.4,.72,y,y+.29))],i*pi/4)
    for s in (-1,1):
        yield 'keeper',block(-9,9,6.48,6.77,s*1.0-.2,s*1.0+.2)
        yield 'journalpost',block(s*8.1-.2,s*8.1+.2,1,6.48,-1.20,1.20)


def facade():
    for c in (-6,0,6):
        for role,m in wedged_bent(1.5,-9,1,7):
            yield role,m.apply_translation([c,0,0])
        for x in (c-1.5,c+1.5):
            yield from mitesaki(x,7,-9,-1)
    for i in (-2,-1,1,2):
        x = i*3
        yield 'plaster',block(x-1.3,x+1.3,1,6.35,-9.08,-8.92)
        for j in range(-6,7):
            yield 'renji',block(x+j*.19-.035,x+j*.19+.035,1,6.35,-9.18,-9.08)
        for y in (1,3,6.15):
            yield 'rail',block(x-1.52,x+1.52,y,y+.2,-9.31,-9.18)
    for z in (-9,-10.8):
        yield 'plate',block(z,-z,8.8,9.12,z-.19,z+.19)
    for i in range(5):
        yield 'tread',block(-2,2,0,1-.2*i,-11.5-.4*i,-11.1-.4*i)


def hall():
    yield 'ishi',block(-11,11,0,.85,-11,11)
    for i in range(74):
        yield 'board',block(-11.1,11.1,.85,1,-11.1+i*.3,-10.8+i*.3)
    for i in range(4):
        yield from turn(facade(),i*pi/2)


def seated_roof(half, run, rise, base, rows, plates, height):
    """Clip packer crowns to the actual piecewise-linear rafter soffits."""
    for role,m in sori(half,half,run,rise,base,rows=rows):
        if role!='taruki':
            yield role,m
            continue
        feet=m.vertices[[0,4]]
        heads=m.vertices[[1,5]]
        a,b=abs(feet[0,::2]).max(),abs(heads[0,::2]).max()
        for r in plates:
            if not b<r<=a:
                continue
            # A short saddle inside this course and within the plate width.
            ends=[]
            for d in (min(a,r+.15),max(b,r-.15)):
                ends.append(feet+(heads-feet)*((a-d)/(a-b)))
            crown=np.array(ends).transpose(1,0,2).reshape(4,3)
            v=m.vertices.copy()
            v[[2,3,6,7]]=crown
            v[[0,1,4,5]]=crown
            v[[0,1,4,5],1]=height
            yield 'saddle',solid(v)
        yield role,m


def members(angle=0):
    yield from hall()
    yield from bearings()
    yield from rotor(angle)
    yield from roof()


def roof():
    yield from seated_roof(12,8,5,9.15,23,(9,10.8),9.12)
    # Exposed gable triangles and a tiled saddle above the hip break.
    for s in (-1,1):
        for i in range(32):
            z = (i+.5)*.25-4
            yield 'gable',block(3.7*s-.1,3.7*s+.1,14.15,18.15-abs(z),z-.125,z+.125)
        for i in range(40):
            for j in range(16):
                m = block(-4+i*.2,-3.8+i*.2,18.15,18.31,*sorted((s*j*.25,s*(j+1)*.25)))
                m.vertices[:,1] -= abs(m.vertices[:,2])
                yield 'kawara',m
    yield 'ridge',block(-4.5,4.5,18.31,18.77,-.24,.24)
