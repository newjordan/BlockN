"""Imagined Inn valley salt ropeway. Metres, Y up; static, not a rated lift."""
from math import atan2, hypot, pi
import numpy as np
import trimesh
from .akita import rod
from .garan import slope
from .kigumi import block, wedged_bent


LANES = (-15,-9,-3,3,9,15)
PITCH = .25
OFFSET = 1.07*hypot(1,PITCH)


def tackle(angle=0):
    """Opposed feather keys spread the split journal into two thrust rings."""
    a = atan2(.04,.24)
    arc = np.linspace(a,pi-a,25)
    r = hypot(.24,.04)
    for s in (-1,1):
        points = [(r*np.cos(t),s*r*np.sin(t),z) for t in arc for z in (-1,1)]
        yield 'jaw',trimesh.convex.convex_hull(np.array(points))
        key = block(-.24,.24,0,.04,-1.1,1.1)
        v = key.vertices
        v[v[:,1]==0,1] = .022*v[v[:,1]==0,2]
        yield 'feather',key.apply_scale([1,s,s])
        yield 'ring',trimesh.creation.annulus(.245,.39,.18,sections=48).apply_translation([0,0,s*.38])
    # Continuous turned profile; radiused rope rests between two flared lips.
    profile = [(.26,-.27),(1.18,-.27),(1.18,-.15),(1,-.09),(1,.09),
               (1.18,.15),(1.18,.27),(.26,.27),(.26,-.27)]
    wheel = trimesh.creation.revolve(profile,sections=48)
    yield 'sheave',wheel.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))


def terminal():
    for x in range(-16,17,4):
        for z in range(-18,19,6):
            yield 'ishi',block(x-.68,x+.68,-5,-4.4,z-.68,z+.68)
            yield 'pier',block(x-.35,x+.35,-4.4,-.8,z-.35,z+.35)
            if x<16:
                yield 'strut',rod((x,-4.2,z),(x+4,-.8,z),.17)
        yield 'girder',block(x-.35,x+.35,-.8,-.25,-18.5,18.5)
    for j in range(-90,90):
        yield 'board',block(-16.5,16.5,-.25,0,j/5,(j+1)/5)
    for bay in (-12,0,12):
        h = 18 if not bay else 14
        for x in range(-16,17,4):
            for role,m in wedged_bent(5.6,x,0,h):
                m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
                yield role,m.apply_translation([0,0,bay])
            yield 'king',block(x-.16,x+.16,h-.47,h+5.6,bay-.16,bay+.16)
            for s in (-1,1):
                yield 'rafter',rod((x,h+5.6,bay),(x,h-.4,bay+6*s),.2)
                yield 'brace',rod((x,h-.47,bay),(x,h+2.6,bay+3*s),.14)
        for s in (-1,1):
            yield 'plate',block(-17,17,h,h+.3,bay+5.6*s-.22,bay+5.6*s+.22)
            for i in range(18):
                z = bay+s*i/3
                for j in range(-54,54):
                    yield slope('kawara' if i<17 else 'fascia',j/3,(j+1)/3,min(z,z+s/3),
                                max(z,z+s/3),lambda x,u:h+5.95-abs(u-bay),.16)
        yield 'ridge',block(-18.5,18.5,h+6.11,h+6.39,bay-.18,bay+.18)
    for s in (-1,1):
        z = 18*s
        for level in (0,5,10):
            yield 'sill',block(-16.4,16.4,level,level+.4,z-.32,z+.32)
            for j in range(-80,80):
                x = j/5
                yield 'baluster',block(x,x+.12,level+.4,level+1.65,z-.08,z+.08)
            yield 'rail',block(-16,16,level+1.65,level+1.82,z-.15,z+.15)
            if level<10:
                for x in range(-16,16,4):
                    yield 'strut',rod((x,level+.4,z),(x+4,level+5,z),.13)
    for z in LANES:
        for x in (-12,0,12):
            y = 7+x*PITCH
            for role,m in tackle():
                yield role,m.apply_translation([x,y,z])
            for s in (-1,1):
                u = z+.74*s
                yield 'stand',block(x-.27,x+.27,0,y-.2433105012,u-.21,u+.21)
                yield 'stay',rod((x-1.7,0,u),(x,y-1,u),.13)


def members():
    for n in (-1,0,1):
        for role,m in terminal():
            yield role,m.apply_translation([64*n,16*n,0])
    for z in LANES:
        def height(x):
            return 7+PITCH*x+OFFSET
        yield 'cable',rod((-78,height(-78),z),(78,height(78),z),.07)
        for x in (-46,-37,-28,-19,19,28,37,46):
            y = height(x)
            for s in (-1,1):
                yield 'hanger',rod((x,y,z),(x,y-2,z+s),.075)
                for i in range(6):
                    yield 'bin',block(x-1.4,x+1.4,y-3.2+i*.2,y-3+i*.2,z+s-.07,z+s+.07)
                    yield 'bin',block(x+1.33*s-.07,x+1.33*s+.07,y-3.2+i*.2,y-3+i*.2,z-.93,z+.93)
            yield 'base',block(x-1.4,x+1.4,y-3.4,y-3.2,z-1.07,z+1.07)
            yield 'salt',block(x-1.26,x+1.26,y-3.2,y-2.1,z-.93,z+.93)
