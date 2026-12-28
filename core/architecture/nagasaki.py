"""Nagasaki Kunchi study: twin dragon ways to a three-crown shrine. Y up, metres."""
from math import atan, sin, cos, pi
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .garan import place, slope
from .kigumi import block, sori, mitesaki


def lug(direction, low, high):
    # Keep the round bore and nose; pull the back semicircle onto three
    # straight edges of a shank ending 700 mm from the pivot.
    m = trimesh.creation.annulus(.104,.32,height=high-low,sections=32)
    m.apply_transform(rotation_matrix(-pi/2,[1,0,0]))
    for p in m.vertices:
        x,y,z = p
        if z*direction>1e-7 and np.hypot(x,z)>.2:
            t = np.arctan2(x,abs(z))*16/pi
            p[0] = .32*np.clip(t/4,-1,1)
            p[2] = direction*.7*min(1,(8-abs(t))/4)
    return m.apply_translation([0,(low+high)/2,0])


def pivot(turn):
    yield 'fork',lug(-1,-.34,-.15)
    yield 'fork',lug(-1,.15,.34)
    yield 'tongue',lug(1,-.14,.14).apply_transform(rotation_matrix(turn,[0,1,0]))
    yield 'peg',rod([0,-.41,0],[0,.41,0],.1)
    yield 'gold',rod([0,.41,0],[0,.49,0],.17)


def poses(side, phase=0):
    x,z = 0,3
    for i in range(28):
        yaw = side*.51*sin(i*pi/4+phase)
        frame = rotation_matrix(yaw,[0,1,0])
        frame[:3,3] = [x,2.6,z]
        yield frame
        x,z = x+2*sin(yaw),z+2*cos(yaw)


def dragon(side):
    frames = list(poses(side))
    dye = 'jade' if side>0 else 'scarlet'
    for i,f in enumerate(frames):
        if i:
            seat = frames[i-1].copy()
            seat[:3,3] = f[:3,3]
            relative = seat[:3,:3].T @ f[:3,:3]
            for role,m in pivot(np.arctan2(relative[0,2],relative[2,2])):
                yield role,m.apply_transform(seat)
        yield 'spine',block(-.32,.32,-.34,.34,.7 if i else 0,1.3 if i<27 else 2).apply_transform(f)
        yield 'staff',rod([0,-2.6,1],[0,-.34,1],.1).apply_transform(f)
        for j in range(20):
            turn = rotation_matrix(j*pi/10,[0,0,1])
            scale = block(.82,.95,-.135,.135,.38,1.62)
            scale.vertices[:,0] -= .15*(scale.vertices[:,2]-1)
            yield dye if j%5 else 'gold',scale.apply_transform(f@turn)
            yield 'rib',block(.72,.82,-.122,.122,.94,1.06).apply_transform(f@turn)
        yield 'cross',block(-.72,.72,-.09,.09,.92,1.08).apply_transform(f)
        yield 'crest',block(-.09,.09,.95,1.53,.86,1.14).apply_transform(f)
    f = frames[0]
    yield dye,block(-1,1,-.48,.96,-1.54,0).apply_transform(f)
    yield 'jaw',block(-.91,.91,-1,-.77,-1.9,0).apply_transform(f)
    for s in (-1,1):
        yield 'gold',rod([s*.6,.8,-.6],[s*1.3,2.1,.4],.14).apply_transform(f)
        yield 'paper',rod([s*.58,.4,-1.54],[s*.58,.4,-1.72],.31).apply_transform(f)
        yield 'ridge',rod([s*.58,.4,-1.72],[s*.58,.4,-1.79],.16).apply_transform(f)
        yield 'paper',block(s*.7-.1,s*.7+.1,-.77,-.48,-1.5,-1.3).apply_transform(f)


def way(side):
    def grade(x,z):
        return 2+(z+54)/6
    tilt = rotation_matrix(-atan(1/6),[1,0,0])
    tilt[:3,3] = [0,2,-54]
    for role,m in dragon(side):
        yield role,m.apply_transform(tilt)
    for z in range(-54,6,3):
        h = grade(0,z)
        for x in (-4,0,4):
            yield 'ishi',block(x-.6,x+.6,0,.4,z-.6,z+.6)
            yield 'post',block(x-.26,x+.26,.4,h-1,z-.26,z+.26)
            yield slope('girder',x-.2,x+.2,z,z+3,lambda x,v:grade(x,v)-.66,.46)
        yield slope('tie',-4.7,4.7,z-.2,z+.2,lambda x,v:grade(x,v)-1,.34)
        for j in range(12):
            u = z+j/4
            yield slope('board',-5,5,u,u+.25,lambda x,v:grade(x,v)-.2,.2)
            for x in (-4.7,4.7):
                yield 'picket',block(x-.06,x+.06,grade(x,u),grade(x,u)+1.2,u,u+.11)
        for x in (-4.7,4.7):
            yield slope('rail',x-.1,x+.1,z,z+3,lambda x,v:grade(x,v)+1.2,.17)
            yield 'standard',block(x-.1,x+.1,h,h+4.5,z-.1,z+.1)
            yield 'paper',rod([x,h+3,z],[x,h+4.3,z],.42)


def sanctuary():
    for x in range(-24,25,4):
        for z in range(-12,13,4):
            yield 'ishi',block(x-.8,x+.8,0,.65,z-.8,z+.8)
            yield 'pier',block(x-.45,x+.45,.65,10.8,z-.45,z+.45)
            if x<24:
                yield 'brace',rod([x,4,z],[x+4,10.8,z],.19)
        yield 'girder',block(x-.32,x+.32,10.8,11.4,-12,12)
    for z in range(-12,13):
        yield 'tie',block(-25,25,11.4,11.8,z-.16,z+.16)
    for j in range(200):
        x = j/4-25
        yield 'board',block(x,x+.25,11.8,12,-12,12)
    for level,(a,b,h) in enumerate([(24,12,21),(16,8,30),(8,4,39)]):
        for x in range(-a,a+1,4):
            for z in range(-b,b+1,4):
                if abs(x)!=a and abs(z)!=b:
                    continue
                yield 'column',block(x-.36,x+.36,12,h-1.8,z-.36,z+.36)
                turn = (0 if z>0 else 2) if abs(z)==b else (3 if x>0 else 1)
                yield from place(mitesaki(0,h-1.8,0,1),x,z,turn)
                if abs(z)==b and x<a and not (level==0 and z<0 and abs(x+2)<14):
                    for j in range(14):
                        u = x+.4+j*.235
                        yield 'renji',block(u,u+.09,h-5,h-2,z-.08,z+.08)
                    yield 'plaster',block(x+.36,x+3.64,h-7,h-5,z-.11,z+.11)
        for s in (-1,1):
            yield 'nuki',block(-a-.6,a+.6,h-2.3,h-1.8,s*b-.21,s*b+.21)
            yield 'nuki',block(s*a-.21,s*a+.21,h-2.3,h-1.8,-b-.6,b+.6)
        for x in range(-a,a+1,4):
            yield "tie",block(x-.22,x+.22,h-2.8,h-2.3,-b-.5,b+.5)
            if level==2:
                t = min(1,(10-abs(x))/5.8)
                yield "king",block(x-.24,x+.24,h-2.3,h+5*(.48*t+.52*t*t),-.24,.24)
        if level:
            for x in range(-a,a+1,4):
                yield "girder",block(x-.24,x+.24,h-8.6,h-8,-b,b)
            for j in range(8*b):
                z = j/4-b
                yield "board",block(-a,a,h-8,h-7.8,z,z+.25)
        run = 5.8 if level==2 else 6
        yield from sori(a+2,b+2,run,5,h,12)
    yield 'ridge',block(-4.2,4.2,44,44.6,-.26,.26)
    for s in (-1,1):
        for j in range(5):
            x = s*(4+j*.28)
            yield 'gold',block(x-.17,x+.17,44+j*j*.08,44.7+j*j*.08,-.24,.24)


def members():
    yield from place(sanctuary(),0,18)
    for side in (-1,1):
        yield from place(way(side),side*9,0)
