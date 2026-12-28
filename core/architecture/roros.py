"""Røros-inspired copper works. Conjectural indexed skip railway; metres, Y up."""
from math import atan, sin, cos, pi
import trimesh
from .garan import place, slope
from .hakama_shoro import rod
from .kanda import bored
from .kigumi import block
from .okamoto import bar

GRADE = atan(.25)
STOPS = (0,-pi/6,-pi/3)
SIDES = (-1,1)


def rotate(a):
    return trimesh.transformations.rotation_matrix(a,[0,0,1])


def quadrant(angle,locked=True):
    """Outboard fan of fixed sockets and one inboard rotating double eye."""
    if not STOPS[-1]<=angle<=0 or locked and angle not in STOPS:
        raise ValueError('skip not indexed')
    yield 'lever',bar(1.55).apply_transform(rotate(angle)).apply_translation([0,0,1.25])
    yield 'journal',bored(-.39,.39,.4,1.6,.32)
    for a in STOPS:
        yield 'socket',bored(-.26,.46,.26,1.6,.32).apply_translation([1.55,0,0]).apply_transform(rotate(a))
    for i in range(16):
        a,b = [-j*pi/48 for j in (i,i+1)]
        yield 'arc',rod((2.07*cos(a),2.07*sin(a),1.6),(2.07*cos(b),2.07*sin(b),1.6),.09)
    for role,r in [('pivot',0),('bolt',1.55)]:
        if not r or locked:
            yield role,trimesh.creation.cylinder(.16,.78,sections=32).apply_translation(
                [r*cos(angle),r*sin(angle),1.49])


def hopper():
    for i in range(15):
        x = -1.5+i*.2
        yield 'board',block(x,x+.2,-.75,-.6,-1.1,1.1)
    for s in SIDES:
        for i in range(9):
            y = -.6+i*.18
            yield 'bin',block(-1.5,1.5,y,y+.18,s*1.02-.08,s*1.02+.08)
        yield 'bin',block(1.42*s-.08,1.42*s+.08,-.6,1.02,-.94,.94)


def skip(angle):
    for role,m in hopper():
        yield role,m.apply_transform(rotate(angle))
    for s in SIDES:
        for role,m in quadrant(angle):
            yield role,m if s>0 else m.apply_scale([1,1,-1])
        z = 1.6*s
        yield 'standard',block(-.27,.27,-1.94,-.4,z-.16,z+.16)
        yield 'runner',block(-2.3,2.3,-2.22,-1.94,z-.15,z+.15)
        yield 'stay',rod((1.03,-1.94,z),(1.04,-1.78,z),.12)
        for x in (-1.7,1.7):
            yield 'wheel',trimesh.creation.cylinder(.38,.24).apply_translation([x,-2.22,1.32*s])
            yield 'axle',rod((x,-2.22,0),(x,-2.22,1.76*s),.11)


def level(x,z):
    return 11+x*.25


def incline():
    for i,a in enumerate(STOPS):
        x = -32+16*i
        for role,m in skip(a):
            yield role,m.apply_transform(rotate(GRADE)).apply_translation(
                [x-2.6*sin(GRADE),level(x,0)+2.6*cos(GRADE),0])
    for i in range(192):
        x = -40+i*.25
        yield slope('board',x,x+.25,-3.2,3.2,lambda x,z:level(x,z)-.38,.18)
        for s in SIDES:
            for j in range(16):
                z = (j if s>0 else -1-j)*.25
                yield slope('shake',x,x+.25,z,z+.25,lambda x,z:level(x,z)+9-abs(z),.14)
    for s in SIDES:
        for h,w,d,t in [(0,1.32,.2,.2),(1.2,3,.11,.15),(5.8,3,.22,.32)]:
            yield slope('rail',-40,8,w*s-d,w*s+d,lambda x,z:level(x,z)+h-t,t)
    for x in range(-40,9,4):
        y = level(x,0)
        for h in (-.38,5.48):
            yield 'tie',block(x-.2,x+.2,y+h-.31,y+h,-3.4,3.4)
        for s in SIDES:
            z = 3*s
            yield 'post',block(x-.2,x+.2,0,y+5.17,z-.2,z+.2)
            yield 'rafter',rod((x,y+5,z*4/3),(x,y+9,0),.14)
            if x<8:
                yield 'brace',rod((x,.2,z),(x+4,y+.31,z),.13)
                yield 'brace',rod((x,y-.69,z+.26*s),(x+4,.2,z+.26*s),.13)


def furnace(h):
    # Open charging face towards the railway; stepped smoke lantern above.
    for s in SIDES:
        for x in range(-6,7,3):
            z = s*5
            yield 'mast',block(x-.3,x+.3,0,h,z-.3,z+.3)
            if x<6:
                for y in range(0,h,6):
                    yield 'brace',rod((x,y,z),(x+3,y+6,z),.21)
        for i in range(60):
            x = i*.2-6
            for y in range(0,h,6):
                yield 'red',block(x,x+.19,y,y+4,s*5.4-.09,s*5.4+.09)
                yield 'lath',block(x,x+.08,y+4,y+6,s*5.4-.06,s*5.4+.06)
        for y in range(0,h+1,3):
            yield 'belt',block(-6.4,6.4,y,y+.24,s*5-.5,s*5+.5)
        for j in range(22):
            z = (j if s>0 else -j-1)*.32
            for i in range(56):
                x = -7+i*.25
                yield slope('slate',x,x+.25,z,z+.32,lambda x,z:h+6-abs(z),.16)
        for i in range(36):
            x = i/3-6
            yield 'vent',block(x,x+.17,h+4,h+8.14,s*2-.1,s*2+.1)
            for j in range(10):
                z = (j if s>0 else -j-1)*.3
                yield slope('copper',x,x+1/3,z,z+.3,lambda x,z:h+10-abs(z),.14)
        for x in range(-6,7,3):
            yield 'tie',block(x-.22,x+.22,h-.4,h,-5.5,5.5)
            yield 'rafter',rod((x,h-1,7*s),(x,h+6,0),.22)
            yield "strut",rod((x,14,s*5),(x,h,s*2),.19)
            if s>0:
                yield "king",block(x-.16,x+.16,h,h+6,-.16,.16)
            yield "knee",rod((x,h,s*3),(x,h+4,s*2),.15)
    for j in range(28):
        r = 3.9-.07*j
        yield 'kiln',trimesh.creation.annulus(r-.48,r,height=.5,sections=24).apply_transform(
            trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,j*.5+.25,0])
    yield 'fire',rod((0,12,0),(0,13.8,0),1.62)
    for i in range(20):
        yield 'board',block(-6,-4,12.65,12.8,-5+i*.5,-4.5+i*.5)


def members():
    yield 'yard',block(-43,24,-.5,0,-24,24)
    for z in (-16,0,16):
        yield from place(incline(),0,z)
        yield from place(furnace(24 if not z else 18),14,z)
