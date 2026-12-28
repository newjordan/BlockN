"""Okamoto, Echizen: speculative monumental washi workshops, metres Y up."""
from math import sin, cos, pi
import numpy as np
import trimesh
from .garan import place, slope
from .kanda import bored
from .kigumi import block


def bar(pitch):
    # Join two open half stocks across the mid-plane, not two capped eyes.
    half = bored(-.29,pitch/2,.29,0,.3)
    half.update_faces(~np.all(np.isclose(half.triangles[:,:,0],pitch/2),axis=1))
    half.remove_unreferenced_vertices()
    other = half.copy().apply_scale([-1,1,1]).apply_translation([pitch,0,0])
    m = trimesh.util.concatenate([half,other])
    m.merge_vertices()
    return m


def linkage(a):
    dx,dy = 2.5*sin(a),-2.5*cos(a)
    yield 'head',bar(2.9).apply_translation([-1.45,3.82,.33])
    yield 'frame',bar(2.9).apply_translation([dx-1.45,3.82+dy,.33])
    for x in (-1.45,1.45):
        turn = trimesh.transformations.rotation_matrix(a-pi/2,[0,0,1])
        yield 'link',bar(2.5).apply_transform(turn).apply_translation([x,3.82,0])
        for u,v in ((x,3.82),(x+dx,3.82+dy)):
            yield 'pin',trimesh.creation.cylinder(.16,.78,sections=32).apply_translation([u,v,.165])


def station(a):
    x,y = 2.5*sin(a),3.82-2.5*cos(a)
    yield 'tub',block(-3.25,3.25,0,.16,-2,2)
    for s in (-1,1):
        for role,m in linkage(a):
            if s<0:
                m.apply_scale([1,1,-1])
            yield role,m.apply_translation([0,0,s*1.18])
        yield 'tub',block(-3.25,3.25,.16,.85,s*1.92-.08,s*1.92+.08)
        yield 'tub',block(s*3.17-.08,s*3.17+.08,.16,.85,-1.84,1.84)
        yield 'handle',block(x+s*1.4-.1,x+s*1.4+.1,y-.51,y-.42,-1.66,1.66)
        for t in (-1,1):
            yield "shoe",block(x+t*1.4-.1,x+t*1.4+.1,y-.42,y-.29,s*1.51-.14,s*1.51+.14)
        yield 'sling',block(-1.8,1.8,4.11,4.24,s*1.51-.16,s*1.51+.16)
        for t in (-1,1):
            yield 'leg',block(3.6*t-.14,3.6*t+.14,0,4.24,s*1.51-.16,s*1.51+.16)
        yield 'lintel',block(-3.75,3.75,4.24,4.54,s*1.51-.18,s*1.51+.18)
    for i in range(100):
        u = x-1.3+i*.026
        yield 'bamboo',block(u,u+.022,y-.51,y-.475,-1.66,1.66)
    yield 'pulp',block(-3.09,3.09,.16,.79,-1.84,1.84)


def workshop(beat):
    for j in (-1,0,1):
        yield from place(station(.43*sin(beat+2*j)),8*j,0)
    for i in range(120):
        yield 'board',block(-12,12,-.23,0,i*.1-6,i*.1-5.9)
    for x in range(-12,13,4):
        yield 'tie',block(x-.17,x+.17,5,5.38,-6,6)
        for s in (-1,1):
            yield 'pillar',block(x-.2,x+.2,0,5,s*5.6-.2,s*5.6+.2)
            yield 'queen',block(x-.15,x+.15,5.38,10.5,s*1.45-.15,s*1.45+.15)
        yield 'collar',block(x-.15,x+.15,10.5,10.8,-1.85,1.85)
    for s in (-1,1):
        yield 'keta',block(-12.5,12.5,5.38,5.68,s*5.6-.17,s*5.6+.17)
        for i in range(60):
            z = (i-30)*.2
            yield 'plaster',block(s*11.85-.09,s*11.85+.09,0,10.86-.9*abs(z+.1),z,z+.2)
            yield 'stile',block(s*12-.06,s*12+.06,0,10.86-.9*abs(z+.1),z,z+.055)
        for i in range(120):
            x = (i-60)*.2
            if s<0 or abs(x+.1)>2:
                yield 'stile',block(x,x+.06,0,5,s*5.62-.08,s*5.62+.08)
                if s<0:
                    yield 'paper',block(x,x+.2,.25,4.8,-5.76,-5.7)
            yield 'vent',block(x,x+.085,9.8,10.85,s*1.45-.08,s*1.45+.08)
        for h,r,w,n in [(11,1.45,7.2,24),(12.28,0,2.18,9)]:
            def roof(x,z):
                return h-.9*abs(z)+.45*(x/13)**8
            a,b = sorted([s*r,s*w])
            for i in range(65):
                x = i*.4-13
                yield slope('rafter',x,x+.115,a,b,lambda x,z:roof(x,z)-.28,.28)
            for i in range(80):
                x = i*.325-13
                for j in range(n):
                    yield slope('kawara',x,x+.325,a+(b-a)*j/n,a+(b-a)*(j+1)/n,roof,.13)
    yield 'ridge',block(-13,13,12.41,12.81,-.2,.2)


def members():
    yield 'earth',block(-43,43,-1,-.23,-27,16)
    for j in (-1,0,1):
        yield from place(workshop(2*j),28*j,-17 if not j else 0)
    for s in (-1,1):
        for j in range(7):
            x = (2+j*1.8)*s
            for z in (1,5,9,13):
                yield 'rack',block(x-.07,x+.07,-.23,2.7,z-.07,z+.07)
            for y in (.18,1.36,2.56):
                yield 'rail',block(x-.08,x+.08,y,y+.1,1,13)
            for i in range(12):
                for y in (.28,1.46):
                    yield 'paper',block(x-.02,x+.02,y,y+1.1,i+1.1,i+1.92)
