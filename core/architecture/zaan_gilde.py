"""Zaan shipwrights' guild: five clock gables and a battery of long pitmans.
Imaginary ceremonial saw palace, metres Y up. External power not modelled.
"""
from math import atan2, cos, sin, sqrt, tau
import trimesh
from trimesh.transformations import rotation_matrix
from .garan import place, slope
from .kigumi import block, wedged_bent
from .stave import _pierced, _round_stock as rod


def slipper():
    """Opposite drive directions; both inner faces stay parallel to the race."""
    oak = _pierced([(2,-.62),(3,-.62),(3,.62),(2,.62)],
                   [(2.25,-.4),(2.75,-.4),(2.75,.4),(2.25,.4)],-.5,1)
    oak.apply_transform(rotation_matrix(tau/4,[1,0,0]))
    for v in oak.vertices:
        if abs(v[2])<.5:
            v[2] += v[1]*.14
    yield 'slipper',oak
    for s in (-1,1):
        gib = block(2.25,2.75,-.72,.72,min(.25*s,.4*s),max(.25*s,.4*s))
        for v in gib.vertices:
            if abs(v[2])>.3:
                v[2] += v[1]*.14
        yield 'gib',gib


def pitman():
    # Square bosses around 32-facet bores, joined by a flush web.
    yield 'link',block(-.18,.18,.35,4.65,-.15,.15)
    for y in (0,5):
        eye = trimesh.creation.annulus(.16,.35,.3,sections=32)
        for v in eye.vertices:
            if max(abs(v[:2]))>.2:
                v[:2] *= .35/max(abs(v[:2]))
        yield 'eye',eye.apply_translation([0,y,0])


def gate(angle):
    x,y = cos(angle),15+sin(angle)
    h = y-sqrt(25-x*x)
    rot = rotation_matrix(-atan2(x,y-h),[0,0,1])
    for role,m in pitman():
        yield role,m.apply_transform(rot).apply_translation([0,h,0])
    for a,b in ((0,h),(x,y)):
        yield 'pin',trimesh.creation.cylinder(.158,.32,sections=32).apply_translation([a,b,0])
    for s in (-1,1):
        z = .28*s
        yield 'crank',rod((0,15,z),(x,y,z),.12)
        yield 'shaft',rod((0,15,.4*s),(0,15,3*s),.21)
        yield 'boss',rod((0,15,.16*s),(0,15,.4*s),.24)
        yield 'cross',block(-2,2,h-.25,h+.25,z-.12,z+.12)
        yield 'race',block(2.5*s-.25,2.5*s+.25,0,13,-.25,.25)
        for level in (h,h-6):
            for role,m in slipper():
                yield role,m.apply_scale([s,1,1]).apply_translation([0,level,0])
        yield 'stile',block(1.8*s-.2,1.8*s+.2,h-5.7,h-.25,-.3,.3)
    yield 'foot',block(-2,2,h-6.3,h-5.7,-.3,.3)
    for j in range(-7,8):
        a = j*.2
        yield 'blade',block(a-.02,a+.02,h-5.7,h-.25,-.22,.22)
        for k in range(26):
            b = h-5.6+k*.2
            tooth = block(a-.02,a+.02,b,b+.08,-.33,-.22)
            tooth.vertices[:,1] += .7*(tooth.vertices[:,2]+.22)
            yield 'tooth',tooth


def facade(head,paint):
    for s in (-1,1):
        for j in range(36):
            x = s*(j+.5)/4
            top = head+15-2*(j//5)
            yield paint,block(x-.125,x+.125,0 if j>=15 else 14,top,-15.6,-15.3)
            yield 'cream',block(x-.125,x+.125,top,top+.36,-15.8,-15.2)
        for level in (2,8,14):
            x = s*6.2
            yield 'glass',block(x-1.44,x+1.44,level,level+4,-15.68,-15.6)
            for j in range(-3,4):
                a = x+j*.48
                yield 'cream',block(a-.045,a+.045,level,level+4,-15.76,-15.68)
            for j in range(9):
                a = level+j*.5
                yield 'cream',block(x-1.55,x+1.55,a-.05,a+.05,-15.79,-15.68)
        yield 'cream',block(s*3.75-.14,s*3.75+.14,0,14,-15.83,-15.6)
    yield 'cream',block(-9,9,14,14.55,-15.9,-15.6)
    h = head+5
    yield 'gold',rod((0,h,-15.6),(0,h,-15.83),3.5)
    yield 'glass',rod((0,h,-15.83),(0,h,-16),3.22)
    for i in range(12):
        a = tau*i/12
        yield 'cream',rod((2.55*sin(a),h+2.55*cos(a),-16),(3*sin(a),h+3*cos(a),-16),.12)
    for a,l in ((-.85,1.8),(1.1,2.45)):
        yield 'gold',rod((0,h,-16.1),(l*sin(a),h+l*cos(a),-16.1),.13)
    yield 'spire',rod((0,h+10.36, -15.5),(0,h+19,-15.5),.17)
    yield 'gold',trimesh.creation.icosphere(2,.75).apply_translation([0,h+19,-15.5])


def hall(i):
    head = 29-4*abs(i)
    paint = ['jade','oxblood','pine'][abs(i)]
    yield 'ishi',block(-10,10,-1,0,-18,18)
    for j in range(-2,3):
        yield from place(gate((i+j)*tau/5),0,j*6)
    for z in range(-15,16,3):
        yield from wedged_bent(8,z,0,head)
        yield 'king',block(-.22,.22,head-.39,head+12,z-.2,z+.2)
        for s in (-1,1):
            x = 8*s
            yield 'brace',rod((x,head-6,z),(x*.53,head-.47,z),.25)
            yield 'spar',rod((x,head,z),(0,head+12,z),.22)
            if z==15:
                continue
            for y in (6,13,head):
                yield paint,block(x-.25,x+.25,y,y+.38,z,z+3)
            for j in range(12):
                a = z+j*.25
                yield paint,block(x-.09,x+.09,13.38,head-.7,a,a+.19)
        if z%6:
            yield 'bearer',block(-8,8,14.36,14.79,z-.22,z+.22)
            for x in (-5,5):
                yield 'mast',block(x-.25,x+.25,0,14.36,z-.25,z+.25)
    for s in (-1,1):
        for k in range(45):
            a,b = sorted([s*k/5,s*(k+1)/5])
            for j in range(80):
                z = j*.38-15.2
                yield slope('kawara',a,b,z,z+.379,lambda x,z: head+12.34-1.5*abs(x),.14)
    yield 'ridge',block(-.23,.23,head+12.34,head+12.8,-15.3,15.3)
    yield from facade(head,paint)
    yield from place(facade(head,paint),0,0,2)


def members():
    yield 'water',block(-62,62,-2,-1.5,-41,28)
    yield 'quay',block(-57,57,-1.5,-1,-19,22)
    for i in range(-2,3):
        yield from place(hall(i),22*i,0)
        for x in (-5,5):
            for z in range(-36,-19,4):
                yield 'pile',rod((22*i+x,-2,z),(22*i+x,.64,z),.37)
            for j in range(72):
                z = -36+j/4
                yield 'board',block(22*i+x-1.3,22*i+x+1.3,-.3,0,z,z+.246)
