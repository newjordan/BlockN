"""Sámi-inspired winter gathering ground. Speculative timber design, metres Y up."""
from math import pi, tan, cos, sin
import numpy as np
import trimesh
from .kigumi import block
from .garan import slope
from .stave import _pierced, _round_stock


def rect(a,b,c,d):
    return [(a,c),(b,c),(b,d),(a,d)]


def gate():
    """Lift-out grille under a removable lintel; drive the two halves from opposite faces."""
    for x in (-2,2):
        yield 'stump',block(x-.24,x+.24,0,2.6,-.36,.36)
        for s in (-1,1):
            yield 'fork',_pierced(rect(x-.24,x+.24,2.6,3.5),rect(x-.1,x+.1,2.8,3),s*.27-.09,.18)
            yield 'horn',_round_stock([x,3.45,s*.27],[x+s*.58,4.45,s*.27],.095)
            yield 'tine',_round_stock([x+s*.32,4,s*.27],[x+s*.22,4.41,s*.27],.055)
        for role,a,b in [('heel',2.8,2.9),('tip',2.9,3)]:
            m = block(x-.1,x+.1,a,b,-.58,.58)
            seam = m.vertices[:,1]==2.9
            m.vertices[seam,1] += .09*m.vertices[seam,2]
            yield role,m
    halves = []
    for a,b,x in [(-2.6,0,-2),(0,2.6,2)]:
        half = _pierced(rect(a,b,2.6,3.2),rect(x-.1,x+.1,2.8,3),-.18,.36)
        half.update_faces(~(half.triangles[:,:,0]==0).all(axis=1))
        halves.append(half)
    beam = trimesh.util.concatenate(halves)
    beam.merge_vertices()
    yield 'lintel',beam
    for y in (.3,2.25):
        yield 'rail',block(-1.76,1.76,y,y+.18,-.1,.1)
    for i in range(-7,8):
        yield 'grille',block(.22*i-.065,.22*i+.065,.48,2.25,-.07,.07)


def fence(a,b):
    for x in np.linspace(a,b,1+int((b-a)/1.8)):
        yield 'stake',block(x-.08,x+.08,0,2.18,-.08,.08)
    for y in (.31,1.62):
        yield 'rail',block(a,b,y,y+.16,.08,.18)
    n = round((b-a)/.17)
    for i in range(n):
        x = a+(i+.5)*(b-a)/n
        yield 'pale',block(x-.069,x+.069,.06,1.94+.053*(i%4),.18,.25)


def cache():
    for x in (-2,2):
        for z in (-2,2):
            yield 'pile',_round_stock([x,0,z],[x,2.35,z],.27)
        yield 'bearer',block(x-.22,x+.22,2.35,2.66,-2.8,2.8)
    for i in range(28):
        yield 'board',block(-3,3,2.66,2.84,-2.8+i*.2,-2.6+i*.2)
    for s in (-1,1):
        for j in range(25):
            h = 2.84+j*.2
            w = min(2.7,(7.84-h)/.96)
            if j<13:
                yield 'log',block(s*2.6-.1,s*2.6+.1,h,h+.2,-2.25,2.25)
            spans = [(-w,-.7),(.7,w)] if s<0 and j<10 else [(-w,w)]
            for a,b in spans:
                yield 'log',block(a,b,h,h+.2,s*2.35-.1,s*2.35+.1)
        def roof(x,z):
            return 7.84-.92*abs(x)
        for j in range(31):
            z = -3.1+j*.2
            a,b = sorted((0,s*3.25))
            yield slope('rafter',a,b,z,z+.12,roof,.14)
            for k in range(13):
                a,b = sorted((s*k*.25,s*(k+1)*.25))
                yield slope('shingle',a,b,z,z+.2,lambda x,z:roof(x,z)+.14,.055)
                yield slope('snow' if k<12 else 'bark',a,b,z,z+.2,lambda x,z:roof(x,z)+.195,.105)
    for x in (-.54,.54):
        yield 'stringer',_round_stock([x,0,-4.4],[x,2.84,-2.8],.09)
    for j in range(10):
        z = -4.4+.16*j
        yield 'tread',block(-.54,.54,.284*j,.284*j+.09,z,z+.16)


def sector():
    for r in (12,30):
        span = r*tan(pi/12)
        for group in (gate(),fence(-span,-2.32),fence(2.32,span)):
            for role,m in group:
                yield role,m.apply_translation([0,0,r])
    for role,m in fence(12/cos(pi/12),30/cos(pi/12)):
        yield role,m.apply_transform(turn(pi/12-pi/2))
    for role,m in cache():
        yield role,m.apply_translation([5,0,37])


def turn(a):
    return np.array([[cos(a),0,sin(a),0],[0,1,0,0],[-sin(a),0,cos(a),0],[0,0,0,1]])


def lodge():
    # Conical pole frame around an open smoke eye. Narrow the stave courses uphill.
    yield 'spar',_round_stock([0,0,8],[0,14,.44],.14)
    for j in range(16):
        a = .8*j
        w = tan(pi/96)
        m = block(-w,w,a,a+.8,0,.11)
        radius = 8.16-.54*m.vertices[:,1]
        m.vertices[:,0] *= radius
        m.vertices[:,2] += radius
        yield ('stripe' if j in (3,4,12) else 'hide'),m


def members():
    yield 'ice',block(-43,43,-.3,0,-43,43)
    for i in range(12):
        for role,m in sector():
            yield role,m.apply_transform(turn(i*pi/6))
    for i in range(96):
        for role,m in lodge():
            if i in (0,1,95) and m.bounds[1,1]<=2.41:
                continue
            if role=='spar' and (i%4 or not i):
                continue
            yield role,m.apply_transform(turn(i*pi/48))
