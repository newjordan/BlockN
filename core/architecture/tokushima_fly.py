"""Imagined Awa puppet festival: three fly houses facing a common raked yard.
Y up, metres. Fixed hex gudgeons; ideal inextensible lines, not a torque model.
"""
from math import pi, sin, cos, sqrt
import numpy as np
import trimesh
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock


def tackle(angle=0):
    """Split at the broadest diagonal so the pin drops into both lower jaws."""
    for z in (-.41,.41):
        for s in (-1,1):
            m = cut_stock([-.49,-.39,-.31,-.1,.1,.31,.39,.49], [0,sqrt(3)/10,1 if s>0 else .46],
                          [z-.14,z-.04,z+.04,z+.14],
                          lambda i,j,k: not (i==3 and j==0 or i in (1,5) and k==1))
            x,y,_ = m.vertices.T
            x[(y==0)&(abs(x)<.11)] *= 2
            if s<0:
                m.apply_scale([1,-1,1])
            yield 'hanger' if s>0 else 'jaw',m
        for x in (-.35,.35):
            yield 'bolt',block(x-.04,x+.04,-.55,1,z-.04,z+.04)
            yield 'head',block(x-.08,x+.08,-.62,-.55,z-.08,z+.08)
    yield 'gudgeon',trimesh.creation.cylinder(.2,1.36,sections=6)
    profile = [(.204,-.22),(.83,-.22),(.83,-.09),(.75,-.05),(.75,.05),
               (.83,.09),(.83,.22),(.204,.22),(.204,-.22)]
    wheel = trimesh.creation.revolve(profile,sections=64)
    yield 'sheave',wheel.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))


def fly(lift,head,scene):
    if not 0<=lift<=10:
        raise ValueError('fly travel')
    top = 6+lift
    yield 'bridge',block(-7,7,top-.4,top,-.47,.47)
    for s in (-1,1):
        for role,m in tackle(-s*lift/.79):
            yield role,m.apply_translation([7*s,head,0])
        for d,end in ((-1,top),(1,16-lift)):
            x = s*(7+d*.79)
            yield 'line', block(x-.04,x+.04,end,head,-.04,.04)
        yield 'weight',block(s*7.79-.32,s*7.79+.32,14-lift,16-lift,-.28,.28)
        for j in range(32):
            def point(k):
                return [7*s+.79*cos(k*pi/32),head+.79*sin(k*pi/32),0]
            yield 'wrap',trimesh.creation.cylinder(.04,segment=[point(j),point(j+1)],sections=8)
    # Painted split bamboo: wave crests, a mountain pass and the rising sun.
    for i in range(128):
        x = i/10-6.4
        for j in range(40):
            y = top-4.4+j/10
            if scene==0:
                level = 12+6*sin(x*2)+3*cos(x*4)
                role = 'indigo' if j<level else 'foam' if j<level+3 else None
            elif scene==1:
                role = 'pine' if j<33-5*abs(x+2) else None
            else:
                role = 'sun' if (x-2)**2+(.1*j-2.5)**2<1.6 else 'sky'
            if role:
                yield role,block(x,x+.099,y,y+.1,-.036,.036)
        if scene<2:
            yield 'cord',block(x+.04,x+.06,top-4.4,top-.4,.036,.046)


def theatre(extra):
    h = 20+extra
    for i,z in enumerate((-3,0,3)):
        for role,m in fly((i*2+extra)%10,h,i):
            yield role,m.apply_translation([0,0,z])
        for sign in (-1,1):
            c = z+sign*.41
            yield 'grid',block(-10,10,h+1,h+1.48,c-.14,c+.14)
    for s in (-1,1):
        yield 'plate',block(s*9-.28,s*9+.28,h+.5,h+1,-7,7)
        for z in (-7,-4,4,7):
            yield 'mast',block(s*9-.25,s*9+.25,1,h+.5,z-.25,z+.25)
        for x in range(-9,10,3):
            yield from mitesaki(x,h+1,s*7,s)
        yield 'girt',block(-11,11,h+2.8,h+3,s*8.8-.22,s*8.8+.22)
        for y in (9,15,h):
            yield 'plaster',block(s*10-.1,s*10+.1,y-4,y,-7,7)
            yield 'plaster',block(-10,10,y-4,y,7.3,7.5)
            for k in range(-28,28):
                yield 'renji',block(s*10-.1,s*10+.1,y,y+1,k/4,k/4+.1)
        for k in range(7):
            yield 'lantern',block(s*9-.42,s*9+.42,2+2*k,3.5+2*k,-7.84,-7.25)
        yield 'rod',block(s*9-.045,s*9+.045,1,h+.35,-7.49,-7.4)
    for z in (-7,-4,4,7):
        yield from wedged_bent(10,z,1,h+1)
    for x in range(-8,9,2):
        yield 'noren' if x%4 else 'gold',block(x-.98,x+.98,h-3,h+.35,-7.35,-7.25)
    yield 'sill',block(-10,10,h+.35,h+.71,-7.4,-7.18)
    yield from sori(13,10,9.86,7,h+3,rows=20)
    yield 'ridge',block(-3.5,3.5,h+10,h+10.6,-.24,.24)
    # Lower rain skirts with a clear well around the flying scenery.
    for y in (9,15):
        yield from sori(13,10,3,2,y,rows=12)
        for s in (-1,1):
            yield "girt",block(-11,11,y-.2,y+.54,s*8.8-.21,s*8.8+.21)
            for x in (-10,10):
                yield from mitesaki(x,y-2,s*7,s)
    for j in range(60):
        yield 'board',block(-11,11,.72,1,j/4-7.5,j/4-7.25)
    yield 'ishi',block(-11,11,0,.72,-7.5,7.5)
    for j in range(24):
        z = -12-j
        for s in (-1,1):
            yield 'bank',block(s*6-5,s*6+5,0,.24+j*.16,z-1,z)
            for k in range(10):
                x = s*6-5+k
                yield 'mat',block(x,x+.98,.24+j*.16,.32+j*.16,z-.9,z-.1)
        yield 'tread',block(-1,1,0,.32+j*.16,z-1,z)


def members():
    yield 'yard',block(-45,45,-.5,0,-38,12)
    for x in (-28,0,28):
        for role,m in theatre(6 if not x else 0):
            yield role,m.apply_translation([x,0,0])
