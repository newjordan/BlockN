"""Bryggen-inspired stepped stockfish exchange. Imagined quay cranes, Y up, metres."""
from math import cos, sin
import trimesh
from .garan import slope
from .kigumi import block
from .shinchi import eye
from .stave import _round_stock as rod
from .woolhall import cut_stock


def trunnions(angle):
    """Twin sliding dovetail shoes; drive along Z before inserting the spindle."""
    for side,z in [('near',-.62),('far',.62)]:
        for role in ('foot','shoe'):
            m = cut_stock([-.42,-.14,.14,.42],[-1.2,-.94,-.64,-.32],[z-.28,z+.28],
                          lambda i,j,k: (j==2 or (j==1 and i==1)) == (role=='shoe'))
            for v in m.vertices:
                if abs(v[0])==.14 and v[1]==-.94:
                    v[0] *= 1.65
            yield side+role,m
        yield side+'ring',eye(.56).apply_translation([0,0,z])
    yield 'spindle',trimesh.creation.cylinder(.118,2.2,sections=24)
    pose = trimesh.transformations.rotation_matrix(-angle,[0,0,1])
    yield 'hub',eye(.64).apply_transform(pose)
    yield 'jib',block(-8,-.32,-.22,.22,-.23,.23).apply_transform(pose)


def crane(h,a):
    for role,m in trunnions(a):
        yield role,m.apply_translation([-6,h,0])
    for z in (-.62,.62):
        yield 'mast',block(-6.42,-5.58,2,h-1.2,z-.28,z+.28)
        yield 'stay',rod((-6,h-2,z),(0,h+1,z),.12)
        yield 'brace',rod((-6,h-4,z),(-3,2,3*z),.16)
    x,y = -6-7.8*cos(a),h+7.8*sin(a)
    yield 'rope',rod((x,y,0),(x,5,0),.054)
    for s in (-1,1):
        yield 'rope',rod((x,5,0),(x+s,3.6,0),.055)
        yield 'band',block(x+.68*s-.07,x+.68*s+.07,2.75,3.65,-.69,.69)
    for j in range(7):
        yield 'bundle',rod((x-1,3.15,.19*(j-3)),(x+1,3.15,.19*(j-3)),.094)


def house(n,paint):
    h = 2+4*n
    for i in range(9):
        x = 4*i
        for z in (-6,6):
            yield 'post',block(x-.24,x+.24,2,h,z-.24,z+.24)
        yield 'wallplate',block(x-.25,x+.25,h,h+.36,-6.66,6.66)
        yield 'king',block(x-.18,x+.18,h+.36,h+6.8,-.18,.18)
        for s in (-1,1):
            yield 'brace',rod((x,h+.36,5.7*s),(x,h+4.8,0),.14)
    for k in range(n):
        y = 2+4*k
        for i in range(9):
            yield 'tie',block(i*4-.22,i*4+.22,y+3.6,y+4,-6.4,6.4)
        if k:
            for i in range(80):
                x = .4*i
                yield 'board',block(x,x+.4,y,y+.13,-5.76,5.76)
        for s in (-1,1):
            z = 6.32*s
            for j in range(12):
                yield paint,block(0,32,y+j/3,y+(j+1)/3,z-.08,z+.08)
            for i in range(8):
                x = 4*i+2
                yield 'brace',rod((x-1.8,y+.1,5.9*s),(x+1.8,y+3.6,5.9*s),.11)
                if i%2:
                    for j in range(9):
                        yield 'rack',block(x-1.45,x+1.45,y+.18+.32*j,y+.32+.32*j,4*s-.7,4*s+.7)
                    for u in (-1.54,1.54):
                        yield 'upright',block(x+u-.09,x+u+.09,y+.13 if k else y,y+3.2,4*s-.7,4*s+.7)
            x = 16+s*16.34
            for j in range(32):
                b = -6+.375*j
                if abs(b+.1875)>1.5:
                    yield paint,block(x-.1,x+.1,y,y+3.84,b,b+.375)
            yield 'fascia',block(x-.16,x+.16,y+3.84,y+4,-6.4,6.4)
            for b in (-5.9,-1.58,1.58,5.9):
                yield 'trim',block(x-.14,x+.14,y,y+3.84,b-.085,b+.085)
            for b in (-3.85,3.85):
                yield 'trim',block(x-.18 if s<0 else x+.1,x-.1 if s<0 else x+.18,y+1,y+3,b-.94,b+.94)
                for r in range(3):
                    for c in range(3):
                        t = b-.83+.57*c
                        yield 'pane',block(x-.21 if s<0 else x+.18,x-.18 if s<0 else x+.21,y+1.11+.61*r,y+1.66+.61*r,t,t+.51)
    yield 'ridge',block(-1.5,33.5,h+6.8,h+7.72,-.22,.22)
    for s in (-1,1):
        def pitch(x,z):
            return h+7.36-s*z
        for j in range(16):
            z = s*(j+.5)*.375
            for x in (-.34,32.34):
                yield paint,block(x-.1,x+.1,h,h+7-abs(z),z-.1875,z+.1875)
        for j in range(7):
            z = s*(j+.5)
            yield 'purlin',block(-1.4,33.4,h+6.72-abs(z),h+7.07-abs(z),z-.14,z+.14)
        for i in range(56):
            x = -1.5+.625*i
            yield slope('rafter',x,x+.17,min(0,7*s),max(0,7*s),lambda x,z:pitch(x,z)-.36,.36)
            for j in range(14):
                z = s*(j+.5)/2
                yield slope('kawara',x,x+.625,z-.25,z+.25,pitch,.13)
        yield slope('trim',-1.65,-1.5,min(0,7*s),max(0,7*s),lambda x,z:pitch(x,z)-.46,.64)


def members():
    yield 'fjord',block(-24,36,-1,0,-72,72)
    for i in range(-4,5):
        n = 8-abs(i)
        for stream in (house(n,('oxide','ochre','cream','rust')[i%4]),crane(4*n,.23+.21*(i%5))):
            for role,m in stream:
                yield role,m.apply_translation([0,0,15*i])
        for j in range(50):
            z = 15*i-7.5+.3*j
            yield 'quay',block(-7,34,1.7,2,z,z+.3)
        for j in range(11):
            x = -6+4*j
            yield 'sill',block(x-.34,x+.34,1.2,1.7,15*i-7.5,15*i+7.5)
            for k in range(-2,3):
                yield 'pile',rod((x,0,15*i+3*k),(x,1.2,15*i+3*k),.32)
