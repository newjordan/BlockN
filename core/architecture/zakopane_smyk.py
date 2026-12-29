"""Smyk: imagined Podhale winter concert palace. Metres, Y up, Z ridge."""
from math import sin, cos, pi
from trimesh.creation import cylinder
from trimesh.transformations import rotation_matrix
from core.architectural_geometry import extrude_profile
from .garan import place, slope
from .hida import timber
from .kigumi import block


def crossing(drive=0):
    """Counter-drive two folding wedges; common face rises 0.16 per metre per key."""
    if not -.25 <= drive <= .25:
        raise ValueError('wedge travel')
    for s in (-1,1):
        # Both ends scribed against the respective blade undersides.
        edge = []
        for divisor,t in [(-.8,-.42),(2.4,-.42),(2.4,.42),(-.8,.42)]:
            x = (7.6-t)/divisor
            edge.append((s*x,.8*x+t))
        m = extrude_profile(edge,.44)
        yield 'scissor',m.apply_translation([0,0,.22*s])
    yield 'saddle',extrude_profile([(-1,1.22),(0,.42),(1,1.22),(1,1.5),(-1,1.5)],.88)
    lift = .32*drive
    for s in (-1,1):
        y = 1.5 if s<0 else 2.3
        m = extrude_profile([(-1.25,y),(1.25,y),(1.25,2.1),(-1.25,1.7)],.74)
        yield 'sole' if s<0 else 'rider',m.apply_translation([drive*s,lift if s>0 else 0,0])
    edge = [(-2.2,2.3),(-2.2,3.05)]
    for i in range(10):
        x = -1.98+.44*i
        edge.extend([(x-.13,3.05),(x,2.88),(x+.13,3.05)])
    edge.extend([(2.2,3.05),(2.2,2.3)])
    yield 'collar',extrude_profile(edge,.84).apply_translation([0,lift,0])
    yield 'king',block(-.09,.09,3.05+lift,7.6+lift,-.28,.28)


def frame(h,z):
    for role,m in crossing():
        yield role,m.apply_translation([0,h+8,z])
    for s in (-1,1):
        x = 10*s
        yield 'ishi',block(x-.72,x+.72,0,.8,z-.72,z+.72)
        yield 'mast',block(x-.46,x+.46,.8,h,z-.46,z+.46)
        yield 'knee',timber((x,h-4,z),(7*s,h+2.4,z),.22)
        yield slope('blade',*sorted((0,11.6*s)),z-.34,z+.34,
                            lambda u,w:h+15.6-1.6*abs(u),.8)
        for side in (-1,1):
            yield 'strut',timber((s*.9,h+10.68,z+side*.52),(s*2.95,h+11.28,z+side*.52),.14)


def sun(h,z):
    for i in range(-24,25):
        x = i*.4
        yield 'glass',block(x-.2,x+.2,h,h+15.6-1.6*(abs(x)+.1),z-.1,z+.1)
    for i in range(-20,21):
        a = i*pi/40
        r = 15.6/(cos(a)+1.6*abs(sin(a)))
        yield 'ray',timber((0,h,z-.24),(r*sin(a),h+r*cos(a),z-.24),.095)
    yield 'sun',cylinder(2,.34,sections=48).apply_translation([0,h,z-.39])
    for i in range(12):
        a = i*pi/6
        b = (1.82*cos(a),h+1.82*sin(a),z-.62)
        for s in (-1,1):
            yield 'petal',timber((.74*cos(a+s*.32),h+.74*sin(a+s*.32),z-.62),b,.065)
    for s in (-1,1):
        yield 'barge',timber((11.6*s,h-2.56,z-.48),(-1.5*s,h+18.4,z-.48),.21)
    yield 'spire',block(-.16,.16,h+16,h+21,z-.44,z-.12)


def hall(h,n):
    end = 4*n
    for z in range(-end,end+1,4):
        yield from frame(h,z)
    yield from sun(h,-end-1)
    yield from place(sun(h,-end-1),0,0,2)
    yield 'ridge',block(-.33,.33,h+16.4,h+16.98,-end-2,end+2)
    for s in (-1,1):
        for j in range(24):
            a,b = sorted((s*j*.48,s*(j+1)*.48))
            for z in range(-end-2,end+2):
                yield slope('kawara',a,b,z,z+1,lambda x,w:h+16.4-1.6*abs(x),.19)
        for y in range(4,h,4):
            yield 'belt',block(s*10-.3,s*10+.3,y-.4,y,-end-1,end+1)
            a,b = sorted((s*8,s*10))
            for i in range(-2*end,2*end):
                yield 'deck',block(a,b,y,y+.18,i*.5,i*.5+.5)
                yield 'spindle',block(s*8-.07,s*8+.07,y+.18,y+1.25,i*.5,i*.5+.12)
            yield 'rail',block(s*8-.11,s*8+.11,y+1.25,y+1.42,-end,end)
        for j in range(7):
            yield 'bench',block(s*(3+j*.68)-.23,s*(3+j*.68)+.23,.8,1.34,-end+3,end-7)
    for i in range(-30,31):
        x = .3*i
        top = h+5-abs(i)*.38+1.5*cos(i*pi/8)
        pipe = cylinder(.14,top-2,sections=12).apply_transform(rotation_matrix(pi/2,[1,0,0]))
        yield 'pipe',pipe.apply_translation([x,1+top/2,end-2])
    yield 'stage',block(-9.5,9.5,.8,2,end-6,end)
    for i in range(6):
        yield 'tread',block(-3,3,.8,1+i*.2,end-7.8+i*.3,end-7.5+i*.3)


def members():
    yield 'floor',block(-84,84,0,.8,-36,36)
    for i in range(-3,4):
        yield from place(hall(28-4*abs(i),8-abs(i)),24*i,0)
