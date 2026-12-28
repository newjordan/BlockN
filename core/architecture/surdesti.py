"""Maramureș-inspired oak church: hooked ground plates and five shingle needles."""
from math import pi
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import brace, cut_stock


def sill(x):
    """Three lengths with opposed returned lips; drive a transverse key between noses."""
    joints = (-3,15)
    zs = [-19]+[z+d for z in joints for d in (-1,-.27,.27,1)]+[25]
    for n in range(3):
        def keep(i,j,k):
            if k%4==0:
                return k//4==n
            # Lower stock rises behind the upper hook. The central void takes the key.
            return (k//4==n and j<(2 if k%4==3 else 1) or
                    k//4+1==n and j>=(1 if k%4==1 else 2))
        yield 'foot' if n!=1 else 'return',cut_stock([x-.4,x+.4],[.4,.7,1,1.3],zs,keep)
    for z in joints:
        yield 'key',block(x-.62,x+.62,.7,1,z-.27,z+.27)


def needle(x,z,y,r,h,rows,cols):
    def face(a,b,c,d,depth,angle):
        m = block(a,b,c,d,0,depth)
        u,v,w = m.vertices.T
        radius = r*(1-.97*v)
        u *= radius
        w += radius
        v *= h
        return m.apply_transform(rotation_matrix(angle,[0,1,0])).apply_translation((x,y,z))
    for side in range(4):
        angle = side*pi/2
        for j in range(rows):
            for i in range(cols):
                a = 2*i/cols-1
                yield shake(i,j),face(a,a+2/cols,j/rows,(j+1)/rows,.055+.009*(j%2),angle)
        for i in range(9):
            a = i*.24-.96
            m = face(a-.018,a+.018,0,1,.15,angle)
            yield 'spar',m.apply_translation([(0,-.15,0,.15)[side],0,(-.15,0,.15,0)[side]])
    yield 'mast',block(x-.13,x+.13,y,y+h,z-.13,z+.13)
    yield 'gold',block(x-.08,x+.08,y+h,y+h+2,z-.08,z+.08)
    yield 'gold',block(x-.68,x+.68,y+h+1.2,y+h+1.36,z-.08,z+.08)


def shake(i,j):
    return ('ash','slate','smoke')[(i*17+j*7+i*j)%3]


def nave_roof(sign,inner,outer,h,pitch,rows):
    def slope(a,b,c,d,e,f):
        m = block(a,b,c,d,e,f)
        x,y,_ = m.vertices.T
        y += h-pitch*(abs(x)-inner)
        return m
    step = (outer-inner)/rows
    for j in range(rows):
        x = sign*(inner+step*(j+.5))
        for i in range(120):
            z = -10+i*.3
            yield shake(i,j),slope(x-step/2,x+step/2,0,.095+.015*(j%2),z,z+.3)
    for z in range(-10,27):
        yield 'rafter',slope(*sorted((sign*inner,sign*outer)),-.3,0,z-.08,z+.08)
    for i in range(int(outer-inner)):
        x = sign*(inner+i+.5)
        yield 'purlin',slope(x-.1,x+.1,-.54,-.3,-10,26)


def tower():
    for x in (-4,4):
        for z in (-18,-10):
            yield 'mast',block(x-.35,x+.35,1.3,33,z-.35,z+.35)
    for level in range(6):
        y = 1.3+4.5*level
        for side in range(4):
            def turn(m):
                return m.apply_transform(rotation_matrix(side*pi/2,[0,1,0])).apply_translation((0,0,-14))
            yield 'tie',turn(block(-4,4,y+4.1,y+4.5,3.78,4.22))
            for s in (-1,1):
                yield 'brace',turn(brace(4*s,y+1.5,4,-2*s,2.6))
            for i in range(32):
                if not level and side in (0,2) and 10<=i<22:
                    continue
                a = i*.25-4
                yield 'oak',turn(block(a,a+.25,y,y+4.5,4.36,4.47))
            if level:
                continue
            for i in range(24):
                a = i*.42-5
                yield 'rail',turn(block(a,a+.09,28.6,30,4.9,5))
            yield 'nuki',turn(block(-5,5,30,30.2,4.85,5.05))
    for y in (28.3,33):
        for i in range(40):
            yield 'board',block(-5.4,5.4,y,y+.3,-19.4+i*.27,-19.13+i*.27)
    for x in (-4,4):
        for z in (-18,-10):
            yield 'oak',block(x-.85,x+.85,33.3,35,z-.85,z+.85)
            yield from needle(x,z,35,1.35,7,20,8)
    yield from needle(0,-14,33.3,3.12,31,80,32)


def members():
    for x in (-7,-4,4,7):
        yield from sill(x)
        for z in range(-18,25,3):
            yield 'ishi',block(x-.64,x+.64,0,.4,z-.64,z+.64)
    for i in range(144):
        z = -19+.3*i
        if z< -10:
            yield 'board',block(-7.5,7.5,1.3,1.5,z,z+.3)
        else:
            yield 'board',block(-7,7,1.3,1.5,z,z+.3)
    for j in range(10):
        yield 'tread',block(-2,2,j*.15,(j+1)*.15,-22+.3*j,-21.7+.3*j)
    yield from tower()
    for s in (-1,1):
        x = 7*s
        for j in range(30):
            z = -19+.3*j
            yield "rail",block(x-.08,x+.08,1.5,2.6,z,z+.09)
        yield "nuki",block(x-.14,x+.14,2.6,2.76,-19,-10)
    for s in (-1,1):
        yield from nave_roof(s,4.5,9,10,1,16)
        yield from nave_roof(s,0,6,22,1.7,32)
        for z in range(-10,25,2):
            for x,y in ((4*s,14.66),(7*s,7.16)):
                yield 'post',block(x-.19,x+.19,1.5,y,z-.19,z+.19)
            yield 'brace',brace(7*s,5,z,-3*s,3)
            yield 'brace',brace(4*s,11,z,-4*s,9)
            if s==1:
                yield 'tie',block(-4,4,14,14.4,z-.16,z+.16)
        for j in range(20):
            for i in range(17):
                z = -10+2*i
                if i%2 and 7<=j<16:
                    continue
                yield 'oak',block(s*7-.15,s*7+.15,1.5+.28*j,1.78+.28*j,z,z+2)
            if j<16:
                yield 'oak',block(s*4-.15,s*4+.15,9.5+.28*j,9.78+.28*j,-10,24)
        for z in range(-7,17,2):
            x = s*2.45
            yield 'seat',block(x-1.3,x+1.3,2,2.14,z,z+.54)
            yield 'back',block(x-1.3,x+1.3,1.5,2.68,z-.12,z)
            for a in (x-1,x+1):
                yield 'leg',block(a-.1,a+.1,1.5,2,z+.27,z+.47)
        for i in range(28):
            x = s*(i+.5)*.25
            yield 'oak',block(x-.125,x+.125,1.5,21.5-1.7*abs(x) if i<16 else 14-abs(x),24,24.18)
    yield 'ridge',block(-.16,.16,21.9,22.22,-10,26)
    yield 'altar',block(-3,3,1.5,2.6,20,23)
    yield 'gold',block(-.18,.18,2.6,12,22,22.4)
    yield 'gold',block(-2,2,9,9.38,22,22.4)
