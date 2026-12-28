"""Seven fan dancers above a processional gate. Metres, Y up, audience at -Z."""
from math import atan2, cos, pi, sin
import numpy as np
import trimesh
from .bonsho import rod
from .garan import place
from .kigumi import block, sori, wedged_bent
from .uto import bored
from .yakushi import tower


def wheel(radius, width, lift=0, drift=0):
    m = trimesh.creation.annulus(.14,radius,width,sections=32)
    v = m.vertices
    rim = np.linalg.norm(v[:,:2],axis=1)>.15
    v[rim,:2] += [lift,drift]
    v[:] = v[:,[2,0,1]]+[0,1,0]
    return m


def follower(phase):
    # Eccentric sheave and broad flat sole. The fork cheeks rise with the sole.
    lift = .32*cos(phase)
    yield 'cam',wheel(.58,.38,lift,.32*sin(phase))
    y = 1.58+lift
    yield 'sole',block(-.27,.27,y,y+.14,-.52,.52)
    for z in (-.27,.11):
        yield 'clevis',bored(-.2,.2,-.18,.2,z,z+.16,0).apply_translation([0,y+.32,0])
    yield 'pushrod',bored(-.12,.12,-.18,3.24,-.11,.11,0).apply_translation([0,y+.32,0])
    yield 'drawkey',block(-.04,.04,y+.28,y+.36,-.39,.39)
    yield 'roller',rod([0,5+lift,-.52],[0,5+lift,-.11],.09)
    # The roller runs in a straight slot between the two sleeve rails.
    rotation = trimesh.transformations.rotation_matrix(atan2(lift,.9),[0,0,1],[-.9,5,0])
    for a in (-.26,.09):
        yield 'sleeve',block(-.58,.62,5+a,5+a+.17,-.48,-.2).apply_transform(rotation)
    for a,b in [(-1.1,-.58),(.62,.86)]:
        yield 'cuff',block(a,b,4.74,5.26,-.48,-.2).apply_transform(rotation)
    yield 'pivot',rod([-.9,5,-.55],[-.9,5,.19],.12)
    for j in range(-5,6):
        a = j*.15
        yield 'fan',rod([.74,5,-.53],[.74+sin(a),5+cos(a),-.53],.038).apply_transform(rotation)
    yield 'stud',rod([.74,5,-.58],[.74,5,-.48],.09).apply_transform(rotation)


def dancer(phase):
    for s in (-1,1):
        for role,m in follower(phase+(pi if s<0 else 0)):
            yield role,m.apply_transform(np.diag([s,1,1,1])).apply_translation([s*1.55,0,0])
        x = s*1.55
        for z in (-.23,.11):
            yield 'guide',block(x-.28,x+.28,3,3.22,z,z+.12)
        for d in (-.28,.12):
            yield 'guide',block(x+d,x+d+.16,3,3.22,-.11,.11)
        yield 'sandal',block(s*.38-.2,s*.38+.2,0,.28,.16,1.21)
        yield 'leg',block(s*.38-.15,s*.38+.15,.28,2.7,.42,.88)
        yield 'eye',block(s*.2-.07,s*.2+.07,5.98,6.06,.09,.14)
    yield 'girt',block(-3,3,2.78,3,.12,.19)
    yield 'robe',block(-.85,.85,2.7,5.48,.19,1.09)
    yield 'obi',block(-.88,.88,3.56,3.98,.13,1.15)
    yield 'mask',block(-.49,.49,5.48,6.4,.14,1.02)
    yield 'hat',rod([0,6.4,.58],[0,6.54,.58],.82)
    yield 'hat',rod([0,6.54,.58],[0,7.23,.58],.38)


def members(phase=0):
    for x in (-34,34):
        yield from place(tower(),x,0)
    for x in range(-21,22,6):
        for z in (-3,3):
            yield 'soseki',block(x-.72,x+.72,0,.5,z-.72,z+.72)
            yield 'pile',block(x-.41,x+.41,.5,5.3,z-.41,z+.41)
        yield 'joist',block(x-.42,x+.42,5.3,5.8,-4,4)
        yield from place(wedged_bent(3,0,6,14.5),x,0,1)
        yield 'bearing',wheel(.38,.45).apply_translation([x,6,0])
        yield 'bed',block(x-.25,x+.25,6,6.62,-.46,.46)
        yield 'stanchion',block(x-.14,x+.14,6,8.78,.52,.82)
        yield 'corbel',block(x-.14,x+.14,8.51,8.78,-.29,.52)
    yield 'shaft',rod([-21.7,7,0],[21.7,7,0],.14)
    for j in range(32):
        z = -4+j*.25
        yield 'board',block(-22,22,5.8,6,z,z+.25)
    for j in range(-3,4):
        for role,m in dancer(phase+j*pi/3):
            yield role,m.apply_translation([6*j,6,0])
        for i in range(15):
            x = 6*j-2.98+i*.4
            yield 'screen',block(x,x+.36,6,13.6,2.67,2.8)
    for z in (-3,3):
        yield 'purlin',block(-22,22,14.5,14.91,z-.25,z+.25)
    yield from sori(23,5,4.92,4,14.14,18)
