"""Toyama Sori. Imagined mountain pilgrimage incline, not a historical railway.
World y up; rolling stock measured in the pitched frame, metres from midspan.
"""
from math import atan, sin, cos, pi
import trimesh
from . import sanmon, tahoto
from .garan import place
from .bonsho import rod
from .woolhall import block, cut_stock

ANGLE = -atan(.375)
PITCH = trimesh.transformations.rotation_matrix(ANGLE,[1,0,0])
PITCH[1,3] = 38
AXES = (-7,-1,1,7)


def bent(h):
    """Continuous four-eye cap; shoulder posts with tapered transverse wedges."""
    xs = [-8] + [x+d for x in AXES for d in (-.32,.32)] + [8]
    # Plane only the four rail beds to grade; leave tenon shoulders level.
    beds = [d for a in (-5.5,-2.5,2.5,5.5) for d in (a-.4,a+.4)]
    xs = sorted(xs+beds)
    cap = cut_stock(xs,[-1,0],[-.62,-.3,.3,.62],
                    lambda i,j,k:k!=1 or xs[i] not in [a-.32 for a in AXES])
    x,y,z = cap.vertices.T
    for a in beds:
        mask = (x==a)&(y==0)
        y[mask] = .375*z[mask]
    yield 'capbeam',cap
    for x in AXES:
        post = cut_stock([-.55,-.32,-.12,.12,.32,.55],[-h,-1,0,.26,.6],[-.55,-.3,.3,.55],
                         lambda i,j,k:j==0 or (k==1 and 1<=i<=3 and not(i==2 and j==2)))
        wedge = block(-.12,.12,0,.26,-1,1)
        for role,m in [('pier',post),('wedge',wedge)]:
            a,b,c = m.vertices.T
            mask = b==.26
            b[mask] -= .08*c[mask]
            yield role,m.apply_translation([x,0,0])


def trestle():
    for z in range(-80,81,5):
        h = 38+.375*z
        for role,m in bent(h-1):
            yield role,m.apply_translation([0,h,z])
        for x in AXES:
            yield 'ishi',block(x-.9,x+.9,0,1,z-.9,z+.9)
            if z<80:
                for y in range(2,int(h)-4,5):
                    for s in (-1,1):
                        a = x+s*.68
                        yield 'wind',rod((a,y,z),(a,y+5,z+5),.15) if s>0 else rod((a,y+5,z),(a,y,z+5),.15)
        for y in range(2,int(h)-5,5):
            for s in (-1,1):
                yield 'brace',rod((s,y,z+.68),(7*s,y+5,z+.68),.18)
                yield 'brace',rod((s,y+5,z-.68),(7*s,y,z-.68),.18)
            yield 'belt',block(-7.7,7.7,y-.15,y+.15,z+.55,z+.89)
    for x in (-5.5,-2.5,2.5,5.5):
        for z in range(-80,80,5):
            m = block(x-.38,x+.38,38,38+.84/cos(ANGLE),z,z+5)
            m.vertices[:,1] += .375*m.vertices[:,2]
            yield 'stringer',m
        yield 'skidrail',block(x-.18,x+.18,.84,1.1,-84,84).apply_transform(PITCH)


def machinery():
    yield 'plinth',block(-.67,.67,-.8,.3,79,83)
    yield 'axle',rod((0,.3,81),(0,2.7,81),.32)
    for i in range(64):
        a,b = i*pi/32,(i+1)*pi/32
        def point(t,r):
            return (r*cos(t),2,81+r*sin(t))
        yield 'rim',rod(point(a,3.75),point(b,3.75),.19)
        if i<32:
            yield 'wrap',rod(point(a,4),point(b,4),.06)
        if i%4==0:
            yield 'spoke',rod(point(a,.32),point(a,3.75),.14)
    for s in (-1,1):
        x,z = 4*s,34*s
        yield 'line',rod((x,2,z+5),(x,2,81),.06)
        yield 'sled',block(x-2,x+2,1.55,2.16,z-5,z+5)
        for d in (-1,1):
            a = x+1.5*d
            yield 'runner',block(a-.23,a+.23,1.1,1.55,z-5,z+5)
            for u in (-4,-2,0,2,4):
                yield 'stake',block(x+1.83*d-.1,x+1.83*d+.1,2.16,4.7,z+u-.1,z+u+.1)
        yield 'stop',block(x-1.7,x+1.7,2.16,4.4,z-4.9,z-4.6)
        for j in range(4):
            for i in range(6-j):
                a = x+.56*(i-(5-j)/2)
                y = 2.44+.28*3**.5*j
                yield 'log',rod((a,y,z-4.6),(a,y,z+4.6),.28)
                yield 'endgrain',rod((a,y,z+4.6),(a,y,z+4.63),.27)


def motion():
    for role,m in machinery():
        yield role,m.apply_transform(PITCH)


def members():
    yield from trestle()
    for s,h in [(-1,8),(1,68)]:
        for x in range(-15,16,5):
            for z in range(83,104,5):
                yield 'column',block(x-.7,x+.7,0,h-1,s*z-.7,s*z+.7)
                for y in range(3,h-2,5):
                    yield 'band',block(x-.8,x+.8,y,y+.35,s*z-.8,s*z+.8)
                    if x<15:
                        yield 'brace',rod((x,y,s*z),(x+5,min(h-1,y+5),s*z),.26)
        yield 'deck',block(-17,17,h-1,h,*sorted((81*s,105*s)))
        for role,m in place(sanmon.members(),0,94*s):
            yield role,m.apply_translation([0,h,0])
        yield 'crag',block(s*30-13,s*30+13,0,68,78,106)
        for role,m in place(tahoto.tower(),30*s,92):
            yield role,m.apply_translation([0,68,0])
    yield from motion()
