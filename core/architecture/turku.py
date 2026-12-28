"""Turku riverfront rope cathedral, conjectural Baltic timber design. Y up, m."""
from math import cos, sin, pi, sqrt
from trimesh.creation import annulus
from core.architectural_geometry import extrude_profile
from .kigumi import block
from .hida import timber

EYES = ((-.33,1.35),(.33,1.35),(0,1.35+.33*sqrt(3)))


def carriage(z):
    # Slide the fork on from the end before fitting the headstocks.
    if abs(z)>44:
        raise ValueError('past headstock')
    rail = [(-.18,0),(.18,0),(.18,.41),(.48,.41),(.48,.72),(-.48,.72),(-.48,.41),(-.18,.41)]
    fork = [(-.76,.18),(-.19,.18),(-.19,.4),(-.49,.4),(-.49,.72),
            (.49,.72),(.49,.4),(.19,.4),(.19,.18),(.76,.18),(.76,1.02),(-.76,1.02)]
    yield 'rail',extrude_profile(rail,90)
    yield 'fork',extrude_profile(fork,1.4).apply_translation([0,0,z])
    for x,y in EYES:
        yield 'eye',annulus(.16,.33,1.1,sections=24).apply_translation([x,y,z])


def walk(z):
    yield from carriage(z)
    for end in (-45.3,45.3):
        yield 'stock',block(-1,1,0,2.5,end-.3,end+.3)
    for i,(x,y) in enumerate(EYES):
        yield 'yarn',timber((x,y,-45),(x,y,z+.55),.048)
        angle = (7-4*i)*pi/6
        def lay(j):
            a = angle+j*pi/8
            return (.09*cos(a),1.54+.09*sin(a),z+2+j*.125)
        yield 'yarn',timber((x,y,z+.55),lay(0),.048)
        for j in range((43-z)*8):
            yield 'hemp',timber(lay(j),lay(j+1),.048)


def nave(h):
    for j in range(-12,13):
        z = j*4
        yield 'tie',block(-5.8,5.8,h-.5,h,z-.18,z+.18)
        yield 'king',block(-.18,.18,h,h+8,z-.16,z+.16)
        for s in (-1,1):
            x = s*5.5
            yield 'post',block(x-.24,x+.24,0,h-.5,z-.24,z+.24)
            yield 'knee',timber((x,h-4,z),(2*s,h-.5,z),.18)
            yield 'strut',timber((0,h+1,z),(3*s,h+4,z),.14)
            if j<12:
                yield 'brace',timber((x,h-4,z),(x,h-.5,z+4),.14)
    for s in (-1,1):
        for j in range(161):
            z = -.6*80+.6*j
            yield 'rafter',timber((6*s,h,z),(0,h+8,z),.105)
        for i in range(20):
            for j in range(160):
                z = -.61*80+j*.61
                m = block(.3*i,.3*(i+1),h+8.18,h+8.29,z,z+.606)
                m.vertices[:,1] -= m.vertices[:,0]*4/3
                m.vertices[:,0] *= s
                if s<0:
                    m.invert()
                yield 'shingle' if (i+3*j)%7 else 'slate',m
        for j in range(98):
            z = j-49
            for i in range(4):
                yield 'lath',block(5.5*s-.06,5.5*s+.06,h-4+i*.85,h-3.7+i*.85,z,z+1)
    for j in range(320):
        z = j*.3-48
        yield 'board',block(-6,6,-.24,0,z,z+.298)
        if j%5==0:
            yield 'joist',block(-6,6,-.6,-.24,z,z+.24)
            for x in (-5,0,5):
                yield 'pile',block(x-.22,x+.22,-3,-.6,z,z+.44)


def belfry():
    for x in (-4,4):
        for z in (-4,4):
            yield 'mast',block(x-.26,x+.26,0,21,z-.26,z+.26)
            yield 'hip',timber((x,21,z),(0,35,0),.17)
    for s in (-1,1):
        for turn in range(2):
            def face(m):
                if turn:
                    m.vertices[:] = m.vertices[:,[2,1,0]]*[1,1,-1]
                return m
            for h in (8,13,17,20.5):
                yield 'belt',face(block(-4.3,4.3,h,h+.5,4*s-.25,4*s+.25))
                for j in range(8):
                    yield 'arcade',face(timber((j-4,h,4*s),(j-3,h-1,4*s),.1))
            for j in range(24):
                for i in range(16):
                    m = block(i/8-1,(i+1)/8-1,21+j*.58,21+(j+1)*.58,-.06,.06)
                    r = 4.7-(m.vertices[:,1]-21)/3
                    m.vertices[:,0] *= r
                    m.vertices[:,2] += s*r
                    yield 'copper',face(m)
    yield 'spire',block(-.12,.12,34,38,-.12,.12)
    yield 'vane',block(0,1.8,37,37.7,-.09,.09)
    for i in range(36):
        yield 'board',block(-5,5,-.24,0,i*.3-5.4,i*.3-5.102)
    for x in (-4,4):
        yield 'pier',block(x-.4,x+.4,-3,-.24,-5,5)


def members():
    yield 'water',block(-27,27,-3,-2.8,-62,52)
    for i in (-1,0,1):
        for stream in (nave(16 if not i else 8),walk(i*14)):
            for role,m in stream:
                yield role,m.apply_translation([12*i,0,0])
        if i:
            for role,m in belfry():
                yield role,m.apply_translation([12*i,0,-53.4])
