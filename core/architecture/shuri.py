"""Shuri-inspired Seiden study, Y up, ceremonial court to the south (-Z)."""
from math import cos, sin, pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .kigumi import block, sori, wedged_bent, mitesaki
from .hakama_shoro import rod
from .tenshukaku import hafu


def dais():
    # Longitudinal battens slide through three transverse, undercut sleepers.
    xs = np.arange(-3,3.1,.75)
    edge = [(-3.5,10.55)]
    for x in xs:
        tail = [(x-.1,10.55),(x-.17,10.34),(x+.17,10.34),(x+.1,10.55)]
        edge.extend(tail)
        yield 'tail',extrude_profile(tail+[(x+.1,10.88),(x-.1,10.88)],4).apply_translation([0,0,1.4])
    for z in (-.3,1.4,3.1):
        yield 'socket',extrude_profile(edge+[(3.5,10.55),(3.5,10),(-3.5,10)],.44).apply_translation([0,0,z])
    for j in range(16):
        z = -.6+j*.25
        yield 'lacquer',block(-3.5,3.5,10.88,11,z,z+.25)
    for j in range(5):
        z = -2.2+.32*j
        yield 'tread',block(-1.6,1.6,10,10.2+.2*j,z,z+.32)
    for x in (-1.55,1.55):
        for s in (-1,1):
            for z in (1,2.2):
                yield 'gold',block(x+s*.78-.09,x+s*.78+.09,11,11.46,z-.09,z+.09)
            yield 'gold',block(x+s*.78-.09,x+s*.78+.09,11.64,12,1,2.2)
        yield 'seat',block(x-.96,x+.96,11.46,11.64,.76,2.38)
        yield 'lacquer',block(x-.96,x+.96,11.64,13.4,2.38,2.56)
        for i in range(-4,5):
            h = 13.4-.04*i*i
            yield 'gold',block(x+i*.2-.06,x+i*.2+.06,11.64,h,2.3,2.38)
    for i in range(39):
        x = (i-19)*.18
        yield 'gold' if i%3 else 'teal',block(x-.09,x+.09,11,14.65,3.23,3.39)


def dragons(x,z,y,height):
    yield 'column',rod([x,y,z],[x,y+height,z],.42)
    sign = np.sign(x)
    def point(i,r):
        a = pi*i/18
        return np.array([x+sign*r*sin(a),y+.3+(height-1)*i/72,z-r*cos(a)])
    for i in range(72):
        yield 'coil',rod(point(i,.52),point(i+1,.52),.14)
        yield 'scale',rod(point(i,.62),point(i+.8,.8),.065)
    h = y+height-.7
    yield 'gold',block(x-.34,x+.34,h-.2,h+.26,z-1.02,z-.38)
    yield 'coil',block(x-.29,x+.29,h-.18,h+.04,z-1.39,z-1.02)
    for s in (-1,1):
        yield 'horn',rod([x+s*.22,h+.2,z-.8],[x+s*.43,h+.69,z-.48],.075)
        yield 'eye',rod([x+s*.21,h+.15,z-1],[x+s*.21,h+.15,z-1.09],.085)


def hall(upper):
    a,b,y = (16,8,10) if upper else (20,12,3)
    for z in range(-b,b+1,4):
        if upper and not z:
            continue
        yield from wedged_bent(a,z,y,y+4)
        for x in range(-a,a+1,4):
            if abs(x)<a:
                for lo,hi in ((0,3.35),(3.61,4)):
                    yield 'hashira',block(x-.23,x+.23,y+lo,y+hi,z-.23,z+.23)
            yield from mitesaki(x,y+4,z,1 if z>0 else -1)
        yield 'beam',block(-a-.5,a+.5,y+5.8,y+6.2,z-.21,z+.21)
    for side in (-1,1):
        for extent,depth,swap in ((a,b,False),(b,a,True)):
            for j in range(-extent,extent,4):
                if not swap and side<0 and abs(j+2)<4:
                    continue
                def panel(l,r,h,k,d):
                    p,q = side*depth-d,side*depth+d
                    return block(p,q,y+h,y+k,l,r) if swap else block(l,r,y+h,y+k,p,q)
                yield 'lacquer',panel(j+.23,j+3.77,0,1,.1)
                yield 'shadow',panel(j+.23,j+3.77,1,3.35,.04)
                for i in range(18):
                    x = j+.28+i*.19
                    yield 'renji',panel(x,x+.07,1,3.35,.09)
                for h in (.92,2.14,3.28):
                    yield 'gold',panel(j+.23,j+3.77,h,h+.07,.11)
    for i in range(-2*a,2*a+1):
        runs = [(-b-.5,5),(7,b+.5)] if not upper and 9<=i<=24 else [(-b-.5,b+.5)]
        for lo,hi in runs:
            yield 'joist',block(i*.5-.1,i*.5+.1,y+6.2,y+6.84,lo,hi)
    if upper:
        for i in range(-8,9):
            yield 'king',block(i*1.0-.1,i+.1,16.84,22.2,-.14,.14)
        yield 'ridge',block(-9,9,22.2,22.69,-.26,.26)
        for s in (-1,1):
            yield from dragons(8*s,0,22.69,2.4)
    else:
        for j in range(72):
            z = -9+.25*j
            spans = [(-17,4.25),(12.25,17)] if 5<=z<7 else [(-17,17)]
            for l,r in spans:
                yield 'board',block(l,r,9.84,10,z,z+.25)
        for z in (5,6.8):
            yield 'header',block(4.1,12.4,9.2,9.84,z,z+.2)
        yield 'landingBeam',block(12.25,12.4,9.2,9.84,5.2,6.8)
        for j in range(32):
            x = 4.25+j*.25
            h = 3+(j+1)*7/32
            yield 'stair',block(x,x+.25,h-.1,h,5.25,6.75)
            for z in (5.25,6.6):
                yield 'string',block(x,x+.25,max(3,h-.55),h-.1,z,z+.15)
    yield from sori(a+3,b+3,10.9 if upper else 6,6.5 if upper else 1.6,y+6,32 if upper else 18)


def members():
    for i in range(3):
        yield 'ishi',block(-25+i,25-i,i,i+1,-20+i,16-i)
    for i in range(15):
        z = -26+.4*i
        yield 'approach',block(-6,6,0,.2*(i+1),z,z+.4)
    yield 'landing',block(-6,6,1,3,-20,-19)
    yield 'landing',block(-6,6,2,3,-19,-18)
    yield from hall(False)
    yield from hall(True)
    yield from dais()
    for s in (-1,1):
        yield from dragons(3*s,-16,3,5.4)
        yield from dragons(3*s,-.05,11,4.8)
        yield 'teal',block(3*s-.33,3*s+.33,8.4,8.92,-16.5,-12)
    yield 'gold',block(-3.8,3.8,8.92,9.32,-16.52,-15.5)
    for role,m in hafu(0,0,True):
        yield role,m.apply_scale([1.65,1.6,1.8]).apply_translation([0,9.672,-16.5])
