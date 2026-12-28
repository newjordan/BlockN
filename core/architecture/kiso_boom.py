"""Kiso timber exchange: five sorting pens below a comb of festival galleries.
Imagined river palace, metres Y up. Waterline +.82; positive opening downstream.
"""
from math import cos, sin, pi
from trimesh.transformations import rotation_matrix
from core.architectural_geometry import extrude_profile
from .akita import rod
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent


def socket(points):
    return extrude_profile(points,.6).apply_transform(
        rotation_matrix(pi/2,[1,0,0])).apply_translation([0,.3,0])


def gudgeon():
    # Butterfly sockets open on the parting line. Circumscribe the turning pin.
    r = .24/cos(pi/16)
    half = [(-.9,0),(-.64,0),(-.7,.31),(-.46,.31),(-.52,0)]
    half += [(r*cos(i*pi/8),r*sin(i*pi/8)) for i in range(8,-1,-1)]
    half += [(.52,0),(.46,.31),(.7,.31),(.64,0),(.9,0),(.9,.55),(-.9,.55)]
    for s in (-1,1):
        yield 'cheek',socket([(x,z*s) for x,z in half])
    for s in (-1,1):
        yield 'butterfly',socket([(s*.58+x,z) for x,z in
            [(-.12,-.31),(.12,-.31),(.06,0),(.12,.31),(-.12,.31),(-.06,0)]])
    yield 'pintle',rod((0,0,0),(0,.6,0),.24)
    yield 'washer',rod((0,.6,0),(0,.7,0),.36)


def gate(angle):
    if not 0<=angle<=pi/2:
        raise ValueError('quarter turn only')
    for hand in (-1,1):
        turn = rotation_matrix(hand*angle+(pi if hand<0 else 0),[0,1,0])
        def moving():
            yield from gudgeon()
            yield 'boom',block(-.45,7.99,.7,1.2,-.36,.36)
            yield 'king',block(3.8,4.2,1.2,2.9,-.16,.16)
            for x,b in ((0,3.8),(7.8,4.2)):
                yield 'brace',rod((x,1.2,0),(b,2.75,0),.105)
        for role,m in moving():
            if role not in ('cheek','butterfly'):
                m.apply_transform(turn)
            yield role,m.apply_translation([-8*hand,0,0])
        yield 'pile',block(-8*hand-.9,-8*hand+.9,-4,0,-.55,.55)


def hall(radius,length,head,rows):
    for i in range(-length,length+1,2):
        for s in (-1,1):
            x = s*radius
            yield 'pile',rod((x,-4,i),(x,1.45,i),.34)
            yield from tokyo(x,head,i,1 if i>=0 else -1)
            if i<length:
                yield "rail",block(x-.11,x+.11,2.9,3.05,i+.2,i+1.8)
        yield 'sill',block(-radius-.4,radius+.4,1.45,1.8,i-.22,i+.22)
        yield from wedged_bent(radius,i,2,head)
        if i%4==0:
            yield 'lantern',rod((0,head-2,i),(0,head-.65,i),.39)
    for i in range(-4*length-4,4*length+4):
        yield 'board',block(-radius-.4,radius+.4,1.8,2,i/4,i/4+.25)
    for s in (-1,1):
        x = s*radius
        yield 'keta',block(x-.19,x+.19,head+.64,head+.94,-length-1,length+1)
    yield from sori(radius+1.6,length+1.6,radius+1.4,radius*.78,head+.52,rows)
    h = head+.52+radius*.78
    yield 'ridge',block(-.25,.25,h,h+.45,radius-length-.3,length-radius+.3)


def members():
    yield from place(hall(6,64,11,19),0,29,1)
    for x in range(-60,61,24):
        yield from place(hall(2.6,20,6,12),x,0)
        for i in range(4):
            yield 'board',block(x-2,x+2,1.8,2,21+.4*i,21.4+.4*i)
    for i in range(5):
        x = 24*(i-2)
        yield from place(gate(i*pi/8),x,-17)
        for j in range(-10,11):
            a = x+j*.71
            for z in (-8,5):
                end = z+10+j%3*.48
                yield 'log',rod((a,.82,z),(a,.82,end),.33)
                yield 'endgrain',rod((a,.82,z-.04),(a,.82,z),.3)
        for s in (-1,1):
            a = x+s*8.68
            yield 'fender',block(a-.24,a+.24,.52,1.24,-16.45,21)
            for j in range(-15,22,3):
                yield 'pile',rod((a,-4,j),(a,.52,j),.24)
    yield 'river',block(-69,69,.4,.82,-31,40)
