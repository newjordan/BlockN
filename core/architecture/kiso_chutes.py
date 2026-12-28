"""Kiso timber exchange: four descending auction bridges. Invented brakes; Y up, m."""
from math import atan, cos, pi
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .aveiro import eye
from .chichibu import roundwood
from .garan import place
from .kigumi import block, wedged_bent, tokyo
from .onbashira import canopy
from .woolhall import cut_stock


SLOPE = -atan(.25)
PITCH = rotation_matrix(SLOPE,[1,0,0])


def socket(radius,y,height,offset):
    # Resolve the eccentric rim at each 1.875-degree release station.
    m = trimesh.creation.annulus(.12,radius,height,sections=192 if offset else 48)
    m.apply_transform(rotation_matrix(pi/2,[1,0,0])).apply_translation([0,y+height/2,0])
    v = m.vertices
    inner = np.linalg.norm(v[:,::2],axis=1)<.15
    v[inner,::2] *= .12/np.abs(v[inner,::2]).max(axis=1)[:,None]
    v[~inner,0] += offset
    return m


def brake(angle):
    """Counter-rotate from tangency to release. Square drive with circular journal."""
    if not 0<=angle<=pi:
        raise ValueError('outside half turn')
    for s in (-1,1):
        x = 1.52*s
        turn = rotation_matrix(s*angle,[0,1,0])
        turn[0,3] = x
        jaw = eye(0,.36,.26).apply_transform(rotation_matrix(-pi/2,[1,0,0]))
        yield 'bearing',jaw.apply_translation([x,-.18,0])
        yield 'journal',socket(.25,-.36,.36,0).apply_transform(turn)
        yield 'cam',socket(.72,0,1.2,-s*.2).apply_transform(turn)
        spindle = cut_stock([-.12,.12],[-.52,-.46,-.36,1.2,1.32,1.4],
                            [-.12,-.05,.05,.12],lambda i,j,k: k!=1 or j not in (1,3))
        yield 'drive',spindle.apply_transform(turn)
        yield 'cotter',block(-.45,.45,-.46,-.36,-.05,.05).apply_transform(turn)
        yield 'lever',block(-.82,.82,1.2,1.32,-.05,.05).apply_transform(turn)


def flume(lane):
    for i in range(-52,52):
        yield 'board',block(-1.02,1.02,-.36,0,i,i+1)
        for s in (-1,1):
            if i%16 not in (0,15):
                yield 'curb',block(s*.85-.12,s*.85+.12,0,.46,i,i+1)
    for s in (-1,1):
        yield 'runner',block(s*.8-.2,s*.8+.2,-.84,-.36,-52,52)
    for j in range(-3,4):
        z = j*16
        yield from place(brake((lane+j)%4*pi/3),0,z)
        for s in (-1,1):
            x = s*1.52
            for a in (-1,1):
                t = z+a*.67
                yield 'seat',block(x-.5,x+.5,-.36,0,t-.17,t+.17)
                yield 'outrigger',block(x-.5,x+.5,-.84,-.36,t-.17,t+.17)
                yield 'lip',block(x-.5,x+.5,-.54,-.36,z+a*.48-.02,z+a*.48+.02)
        log = roundwood(.6,7,0,-3.5,0).apply_transform(rotation_matrix(pi/2,[1,0,0]))
        yield 'hinoki',log.apply_translation([0,.6,z])


def exchange(h):
    for x in range(-24,25,8):
        for z in (-5,5):
            yield 'pier',block(x-.52,x+.52,0,h-.6,z-.52,z+.52)
        yield 'capbeam',block(x-.48,x+.48,h-.6,h,-6,6)
    for z in range(-5,6,2):
        for x in range(-24,24,8):
            yield 'joist',block(x+.48,x+7.52,h-.48,h,z-.14,z+.14)
    for i in range(-65,65):
        yield 'board',block(i*.4,i*.4+.4,h,h+.22,-6,6)
    for x in range(-24,25,4):
        yield from place(wedged_bent(5,-x,h+.22,h+6),0,0,1)
        for s in (-1,1):
            yield from tokyo(x,h+6,s*5,s)
        yield 'king',block(x-.2,x+.2,h+5.61,h+11,-.2,.2)
    for s in (-1,1):
        yield 'lintel',block(-26,26,h+5.8,h+6,s*5.36-.16,s*5.36+.16)
        yield 'eave',block(-26,26,h+6.64,h+6.82,s*5.8-.18,s*5.8+.18)
        for i in range(-100,100):
            x = i*.25
            yield 'renji',block(x,x+.08,h+.22,h+1.5,s*5.8-.06,s*5.8+.06)
            if i%16<8:
                yield 'banner',block(x,x+.25,h+3.6,h+5.8,s*5.36-.04,s*5.36+.04)
        yield 'rail',block(-25,25,h+1.5,h+1.66,s*5.8-.1,s*5.8+.1)
    yield from canopy(27,8,h+6,5)


def members():
    yield 'earth',block(-28,28,-.4,0,-52,52)
    for i in range(-3,3):
        x = 8*i+4
        for role,m in flume(i):
            yield role,m.apply_transform(PITCH).apply_translation([x,14,0])
        for j in range(-12,13):
            z = 4*j
            y = 14+z/4-.84/cos(SLOPE)
            sleeper = block(x-2,x+2,y-.4,y,z-.22,z+.22)
            v = sleeper.vertices
            v[v[:,1]>y-.1,1] += (v[v[:,1]>y-.1,2]-z)/4
            yield 'sleeper',sleeper
            for s in (-1,1):
                u = x+s*1.4
                yield 'pile',block(u-.22,u+.22,0,y-.4,z-.22,z+.22)
    for z in (-36,-12,12,36):
        yield from place(exchange(19+z/4),0,z)
