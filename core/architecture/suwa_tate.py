"""Suwa Tate. Imagined lake festival four-bar erection frames, Y up, metres."""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import kondo
from .bonsho import rod
from .mino import sleeve
from .kigumi import block, wedged_bent, sori
from .woolhall import cut_stock

SITES = [(-21,-16),(21,-16),(21,16),(-21,16)]


def poses(i,t):
    """World pivots and X rotations. Intersect two 9 m circles in the outward plane."""
    x,z = SITES[i]
    s = np.sign(z)
    a = np.pi/4*(1+np.cos(np.pi*t/12+i*np.pi/2))
    y,u = 14*np.cos(a),14*np.sin(a)
    axis = np.arctan2(u-8,y)
    bend = np.arccos(np.hypot(y,u-8)/18)
    base = np.array([x,6,z])+np.zeros_like(a)[...,None]
    yield base,s*a
    yield base+[0,0,s*8],s*(axis-bend)
    yield base+np.stack((0*a,y,s*u),axis=-1),s*(axis+bend+np.pi)


def cradle():
    for s in (-1,1):
        x = s*1.2
        yield 'bearing',sleeve(.8,.45,.85,False,True).apply_translation([x,0,0])
        yield 'stool',block(x-.4,x+.4,-2,-.85,-.85,.85)


def pillar():
    yield 'fir',cut_stock([-.75,.75],[-1,-.25,.25,13.75,14.25,15],[-.75,-.25,.25,.75],
                          lambda i,j,k:not(k==1 and j in (1,3)))
    for h,r in [(0,1.94),(14,1.6)]:
        yield 'axle',block(-r,r,h-.25,h+.25,-.25,.25)
        for s in (-1,1):
            if not h:
                yield 'journal',sleeve(.8,.25,.444,True).apply_translation([s*1.2,0,0])
                yield 'stop',sleeve(.28,.25,.64,True).apply_translation([s*1.75,0,0])
            else:
                yield 'bush',sleeve(.46,.25,.4,True).apply_translation([s*1.3,h,0])
    yield 'bole',rod((0,15,0),(0,33,0),.74)
    for y in (16,25,32):
        for j in range(6):
            h = y+j*.12
            yield 'straw',rod((0,h,0),(0,h+.118,0),.84)
    yield 'gold',rod((0,33,0),(0,33.4,0),.77)


def links(upper):
    for s in (-1,1):
        x = s*(1.3 if upper else 1.8)
        for h in (0,9):
            yield ('eye' if h or s==1 else 'rooteye'),sleeve(.46,.405,.58,False,True).apply_translation([x,h,0])
        yield 'link',block(x-.23,x+.23,.58,8.42,-.31,.31)
        if not upper:
            yield 'knuckle',rod((s,9,0),(s*2.14,9,0),.4)


def motion():
    for i in range(4):
        for parts,(p,a) in zip((pillar(),links(False),links(True)),poses(i,0)):
            for role,m in parts:
                yield role,m.apply_transform(rotation_matrix(a,[1,0,0])).apply_translation(p)


def members():
    yield 'lake',block(-48,48,-1,0,-55,55)
    for x in range(-32,33,4):
        for z in range(-28,29,4):
            yield 'pile',block(x-.32,x+.32,0,3.2,z-.32,z+.32)
        yield 'joist',block(x-.3,x+.3,3.2,3.8,-29,29)
    for j in range(-116,116):
        yield 'board',block(-33,33,3.8,4,j/4,j/4+.25)
    for x,z in SITES:
        for role,m in cradle():
            yield role,m.apply_translation([x,6,z])
        u = z+np.sign(z)*8
        # Separate stub pins leave the horizontal bole a clear central lane.
        for s in (-1,1):
            yield 'fulcrum',rod((x+s,6,u),(x+s*2.2,6,u),.4)
            b = x+s*1.27
            yield 'stool',block(b-.25,b+.25,4,5.42,u-.58,u+.58)
            yield 'socket',sleeve(.5,.4,.58,False,True).apply_translation([b,6,u])
    for role,m in kondo.members():
        yield role,m.apply_translation([0,4,0])
    for s in (-1,1):
        for x in (3,5,7,9,11):
            for z in (-8,-4,0,4,8):
                b = s*x
                yield 'mat',block(b-.89,b+.89,5.2,5.28,z-1.49,z+1.49)
                yield 'seat',block(b-.57,b+.57,5.28,5.39,z-.5,z+.5)
        for z in (2.6,3.5):
            yield 'gold',rod((s*.7,7.22,z),(s*.7,7.4,z),.32)
            yield 'paper',rod((s*.7,7.4,z),(s*.7,7.82,z),.25)
    # Paired two-level viewing galleries, open toward the central court.
    for x in (-28,28):
        for h in (4,10):
            for z in range(-24,25,2):
                for role,m in wedged_bent(3,z,h,h+5.8):
                    yield role,m.apply_translation([x,0,0])
                for s in (-1,1):
                    b = x+3*s
                    yield 'lamp',rod((b,h+3.7,z+.7),(b,h+4.8,z+.7),.38)
                    yield 'rail',block(b-.1,b+.1,h+4.8,h+5,z,z+2)
            if h==4:
                for j in range(-100,100):
                    yield 'board',block(x-3.4,x+3.4,9.8,10,j/4,j/4+.25)
            for role,m in sori(5,26,4.9 if h==10 else 1.8,3 if h==10 else 1,h+5.6,14):
                yield role,m.apply_translation([x,0,0])
    yield from motion()
