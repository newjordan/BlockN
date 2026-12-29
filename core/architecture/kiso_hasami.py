"""Kiso Hasami — imagined cliff sanctuary and expanding river scissors. Y up, m."""
from math import pi, sin, cos
from trimesh.transformations import rotation_matrix
from core.architectural_geometry import extrude_profile
from .kigumi import block, wedged_bent, tokyo
from .nagahama import roof
from .naruto_uzu import beacon
from .bonsho import rod
from .mino import sleeve

CELLS = range(-4,5)
BANK = -9
START = 26


def gudgeon():
    # Two C jaws meet along the diameter of the pintle.
    arc = [(.19*cos(i*pi/24),.19*sin(i*pi/24)) for i in range(25)]
    for s in (-1,1):
        m = extrude_profile([*arc,(-.54,0),(-.54,.37),(.54,.37),(.54,0)],.42)
        m.vertices[:] = m.vertices[:,[0,2,1]]
        m.invert()
        yield ('fore' if s<0 else 'aft'),m.apply_transform(rotation_matrix((1-s)*pi/2,[0,1,0]))


def link(i,s):
    yield from gudgeon()
    for d in (-1,1):
        a,b = sorted((d*.54,d*3.68))
        yield 'boom' if s>0 else 'return',block(a,b,-.21,.21,-.16,.16)
        eye = sleeve(.42,.19,.32,False,True)
        eye.vertices[:] = eye.vertices[:,[2,0,1]]
        yield 'eye',eye.apply_translation([4*d,0,0])
        if d==1 or i==-4:
            yield 'rivet',rod((4*d,-.46-.21*s,0),(4*d,.46-.21*s,0),.18)
        if s<0:
            for j in range(6):
                x = d*(.82+.51*j)
                yield 'tooth',block(x-.09,x+.09,-1.24,-.21,-.14,.14)
    if s<0:
        yield 'pivot',rod((0,-.21,0),(0,.63,0),.18)
        for h in (-.33,.63):
            yield 'cap',rod((0,h,0),(0,h+.12,0),.31)


def motion():
    for i in CELLS:
        for s in (-1,1):
            a = START*pi/180
            for r,m in link(i,s):
                yield r,m.apply_transform(rotation_matrix(s*a,[0,1,0])).apply_translation([8*i*cos(a),.86+s*.21,BANK])


def gallery():
    for z in range(-42,43,3):
        yield from wedged_bent(5,z,16,21)
        for s in (-1,1):
            x = 5*s
            yield from tokyo(x,21,z,1 if z>=0 else -1)
            if z<42:
                for j in range(12):
                    a = z+j/4
                    yield 'rail',block(x-.06,x+.06,16,17,a,a+.07)
                yield 'rail',block(x-.1,x+.1,17,17.16,z,z+3)
                yield 'lamp',rod((x,19,z+1.5),(x,20.5,z+1.5),.38)
        for x in (-5,5):
            yield 'pile',block(x-.43,x+.43,-1,15.2,z-.43,z+.43)
            if z<42:
                for h in (1,6,11):
                    yield 'brace',rod((x,h,z),(x,h+4,z+3),.2)
                    yield 'brace',rod((x,h,z+3),(x,h+4,z),.2)
        yield 'girder',block(-6,6,15.2,15.74,z-.35,z+.35)
        if abs(z)<=9 or abs(z)>=30:
            yield 'carrier',block(-9,9,21.32,21.86,z-.21,z+.21)
            for x in (-3,3):
                yield 'strut',block(x-.2,x+.2,20.61,21.32,z-.1,z+.1)
    for j in range(-24,24):
        yield 'board',block(j/4,(j+1)/4,15.74,16,-43,43)
    for x in (-5,5):
        yield 'keta',block(x-.2,x+.2,21.64,21.86,-43,43)
    for z in (-18.5,18.5):
        for r,m in roof(7,9.5,20.8,3.8,19,54):
            yield r,m.apply_translation([0,0,z])
    for z in (-6,-3,0,3,6):
        for s in (-1,1):
            x = s*2.9
            yield 'mat',block(x-.96,x+.96,16,16.09,z-1.16,z+1.16)
            yield 'desk',block(x-s*.55-.35,x-s*.55+.35,16.5,16.61,z-1,z+1)
            for d in (-1,1):
                yield 'foot',block(x-s*.55-.3,x-s*.55+.3,16.09,16.5,z+d*.78-.1,z+d*.78+.1)
                yield 'paper',block(x-s*.55-.25,x-s*.55+.25,16.61,16.63,z+d*.46-.34,z+d*.46+.34)


def members():
    yield 'sea',block(-52,52,-1,0,-28,20)
    for s in (-1,1):
        for j in range(24):
            z = -28+2*j
            for k in range(6):
                x = s*(37+k*2+sin(j*.72))
                yield 'ishi',block(x-1,x+1,-1,3+k*2+2*cos(j*.6),z,z+2)
        for j in range(14):
            x = s*(3+j*2.3)
            yield 'log',rod((x,.08,-25+j%3),(x,.08,-18+j%3),.31)
    for r,m in gallery():
        yield r,m.apply_transform(rotation_matrix(pi/2,[0,1,0])).apply_translation([0,0,6])
    for x,n in [(-36,3),(0,5),(36,3)]:
        for j in range(-4*(n+4),4*(n+4)):
            yield 'board',block(x+j/4,x+(j+1)/4,21.86,22,2-n,10+n)
        for r,m in beacon(n):
            yield r,m.apply_translation([x,16,6])
    yield 'anchor',rod((0,-1,BANK),(0,.32,BANK),.75)
    yield from motion()
