"""Hakone-inspired mountain customs road, speculative balanced booms. Y up, m."""
from math import pi, sin
import numpy as np
import trimesh
from .garan import place, slope
from .kigumi import block
from .okamoto import bar


def barrier(angle):
    """Second peg withdrawn before lifting; ballast density four times cedar."""
    turn = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    arm = bar(.9)
    x = arm.vertices[:,0]
    x[np.isclose(x,-.29)] = -2
    x[np.isclose(x,1.19)] = 6
    yield 'boom',arm.apply_transform(turn)
    # First moment of rectangular blank less eccentric 32-gon eye.
    moment = .3*(8*.58*2 - .9*16*.164**2*sin(pi/16))
    depth = moment/(4*2*.8*.8*1.6)
    for s in (-1,1):
        yield 'bearing',bar(.9).apply_translation([0,0,s*.32])
        a,b = sorted([s*.15,s*(.15+depth)])
        yield 'ballast',block(-2,-1.2,-.4,.4,a,b).apply_transform(turn)
    yield 'axle',trimesh.creation.cylinder(.16,1.14,sections=32)
    if angle==0:
        yield 'bolt',trimesh.creation.cylinder(.16,1.26,sections=32).apply_translation([.9,0,0])


def checkpoint(angle):
    for role,m in barrier(angle):
        yield role,m.apply_translation([-3,2.35,0])
    for s in (-1,1):
        yield 'fork',block(-3.22,-2.78,0,2.06,s*.32-.15,s*.32+.15)
        for j in range(32):
            x = s*(6+j*.375)
            yield 'stake',block(x-.17,x+.17,0,4.8,-.16,.16)
            yield slope('point',x-.17,x+.17,-.16,.16,lambda x,z:4.8+z,.32)
        for y in (1,3.9):
            a,b = sorted([s*5.6,s*18])
            yield 'nuki',block(a,b,y,y+.19,-.36,-.16)
    yield 'rest',block(2.7,3,0,2.06,-.2,.2)
    for x in (-10,-6,6,10):
        for z in (-3,3):
            yield 'ishi',block(x-.5,x+.5,0,.5,z-.5,z+.5)
            yield 'pillar',block(x-.32,x+.32,.5,8,z-.32,z+.32)
            yield 'masu',block(x-.55,x+.55,8,8.38,z-.55,z+.55)
        yield 'tie',block(x-.27,x+.27,8.38,8.86,-4,4)
    for s in (-1,1):
        yield 'keta',block(-11,11,8.86,9.26,s*3-.24,s*3+.24)
        for j in range(40):
            x = (6+j*.1)*s
            for t in (-1,1):
                yield 'renji',block(x-.028,x+.028,1,7.9,t*3-.06,t*3+.06)
    for j in range(90):
        yield 'board',block(-10.5,10.5,9.26,9.5,j*.08-3.6,j*.08-3.52)
    for x in range(-10,11,2):
        yield 'collar',block(x-.14,x+.14,12.7,13,-3.5,3.5)
        yield 'king',block(x-.11,x+.11,13,15.1,-.12,.12)
        for s in (-1,1):
            yield 'post',block(x-.13,x+.13,9.5,12.7,s*3-.13,s*3+.13)
    for s in (-1,1):
        for j in range(100):
            x = j*.2-10
            for y,h in [(9.5,1.1),(12,.7)]:
                yield 'plaster',block(x,x+.2,y,y+h,s*3-.05,s*3+.05)
            yield 'renji',block(x,x+.055,10.6,12,s*3-.05,s*3+.05)
        a,b = sorted([0,s*5])
        def roof(x,z):
            return 15.4-.83*abs(z)+.065*z*z+.83*(x/12)**8
        for j in range(80):
            x = j*.3-12
            for k in range(5):
                yield slope('rafter',x,x+.12,a+k,a+k+1,lambda x,z:roof(x,z)-.3,.3)
            for k in range(22):
                yield slope('kawara',x,x+.3,a+k*5/22,a+(k+1)*5/22,roof,.13)
        for j in range(60):
            z = (j-30)*.1
            yield 'gable',block(s*10-.08,s*10+.08,9.5,roof(10,z+.05)-.27,z,z+.1)
    for j in range(80):
        x = j*.3-12
        yield slope('ridge',x,x+.3,-.17,.17,lambda x,z:roof(x,0)+.13,.46)


def members():
    for j,angle in enumerate((0,.48,.96)):
        z,h = 24-24*j,3*j
        yield 'earth',block(-18,18,-2,h,z-12,z+12)
        for role,m in checkpoint(angle):
            yield role,m.apply_translation([0,h,z])
        if j<2:
            for i in range(18):
                yield 'tread',block(-5,5,h,h+(18-i)/6,z-12+i*.4,z-11.6+i*.4)
        for s in (-1,1):
            x = s*17.6
            for i in range(96):
                u = z-12+i*.25
                rise = (4-i//6)*.75 if j<2 and i<24 else 0
                yield 'pale',block(x-.14,x+.14,h,h+4+rise,u,u+.23)
            for y in (h+.6,h+3.4):
                yield 'rail',block(x-.12-s*.26,x+.12-s*.26,y,y+.18,z-12,z+12)
