"""Zen monks' hall study. Two tan flank the processional path; Y up, metres."""
from math import sin, cos, pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .kigumi import block, mitesaki, sori, wedged_bent
from .hakama_shoro import rod
from .uto import bored


def tan(side):
    # Four rows of short legs under continuous runners and transverse joists.
    for x in (5,10,15,20):
        c = side*x
        for z in range(-10,11,2):
            yield 'leg',block(c-.12,c+.12,1,1.42,z-.12,z+.12)
        yield 'runner',block(c-.13,c+.13,1.42,1.62,-10.5,10.5)
    for z in np.linspace(-10,10,41):
        yield 'joist',block(side*12.5-8.5,side*12.5+8.5,1.62,1.84,z-.07,z+.07)
    for i in range(17):
        x = side*(4.5+i)
        for j in range(10):
            z = 2*j-10
            yield 'igusa',block(x-.46,x+.46,1.84,1.94,z,z+2)
            for s in (-1,1):
                u = x+.48*s
                yield 'heri',block(u-.02,u+.02,1.84,1.94,z,z+2)
            if not j%2:
                yield 'cushion',rod([x,1.94,z+1],[x,2.09,z+1],.35)


def _casting():
    # Paired clevises around pierced bronze ears. Pins slide out along Z.
    for s in (-1,1):
        x = s*1.25
        for a,b in ((-.23,-.07),(.07,.23)):
            yield 'fork',bored(-.18,.18,-.24,3.35,a,b,0).apply_translation([x,6,-8])
        yield 'ear',bored(-.13,.13,-.55,.19,-.07,.07,0).apply_translation([x,6,-8])
        yield 'pin',block(x-.04,x+.04,5.96,6.04,-8.36,-7.64)
    edge = [(-1.6,5.45),(1.6,5.45)]
    for i in range(121):
        a = pi*i/120
        r = 2+.27*cos(10*a)
        edge.append((r*cos(a),5.2-r*sin(a)))
    yield 'bronze',extrude_profile(edge,.14).apply_translation([0,0,-8])
    for radius,start,end in ((.64,-8.07,-8.16),(.44,-8.16,-8.26)):
        yield 'boss',rod([0,4.46,start],[0,4.46,end],radius)


def unpan():
    for role,m in _casting():
        m.vertices[m.vertices[:,1]<9,1] += .5
        yield role,m


def dragon():
    # Spiral relief on the underside of the plank ceiling.
    def point(i):
        a = i*pi/64
        r = 1+i*.029
        return np.array([r*cos(a),8.72-.0015*i,r*sin(a)])
    for i in range(192):
        p,q = point(i),point(i+1)
        yield 'jade',rod(p,q,.18+.0015*i)
        if not i%2:
            yield 'scale',rod(p,q+[0,-.4-.0015*i,0],.115)
    yield 'jade',block(-7.26,-5.84,7.95,8.9,-1.6,.55)
    yield 'gold',block(-7.19,-5.91,7.88,8.55,-2.48,-1.6)
    for s in (-1,1):
        x = -6.55+s*.43
        yield 'eye',rod([x,7.95,-1.16],[x,7.77,-1.16],.2)
        yield 'gold',rod([x,8.32,.18],[x+s*1.45,8.55,2.54],.14)
        yield 'gold',rod([x,8.16,-2.23],[x+s*2.31,8.65,-3.72],.06)


def members():
    yield 'ishi',block(-25,25,0,.86,-13,13)
    for z in np.linspace(-13,13,104,endpoint=False):
        yield 'board',block(-25,25,.86,1,z,z+.25)
    for i in range(5):
        yield 'tread',block(-3,3,0,.2*(i+1),-15+.4*i,-14.6+.4*i)
    for s in (-1,1):
        yield from tan(s)
        for x in range(-20,21,4):
            if not x and s<0:
                continue
            yield 'hashira',block(x-.28,x+.28,1,10,s*12-.28,s*12+.28)
            yield from mitesaki(x,10,s*12,s)
        for x in range(-22,23,4):
            base = 6 if abs(x)==2 and s<0 else 1
            yield 'plaster',block(x-1.72,x+1.72,base,9.35,s*12-.08,s*12+.08)
            for u in np.linspace(x-1.6,x+1.6,17):
                yield 'renji',block(u-.05,u+.05,max(base,3),8,s*12+s*.14-.06,s*12+s*.14+.06)
        yield 'beam',block(-24,24,11.8,12.2,s*13.8-.2,s*13.8+.2)
    for z in range(-12,13,4):
        yield from wedged_bent(24,z,1,10)
        for s in (-1,1):
            yield from mitesaki(24*s,10,z,1 if z>=0 else -1)
            if z<12:
                yield 'plaster',block(24*s-.1,24*s+.1,1,9.35,z+.2,z+3.8)
        if abs(z)<12:
            for x in (-22,22):
                yield 'mast',block(x-.24,x+.24,1,9.35,z-.24,z+.24)
    for x in range(-22,23,2):
        yield 'batten',block(x-.12,x+.12,9.06,9.35,-10,10)
    for i in range(80):
        z = -10+.25*i
        spans = [(-22,-1.43),(-1.07,1.07),(1.43,22)] if -8.25<=z<-7.75 else [(-22,22)]
        for a,b in spans:
            yield 'indigo',block(a,b,8.9,9.06,z,z+.25)
    yield from dragon()
    yield from unpan()
    for x in range(-20,21,4):
        if x==0:
            continue
        yield 'tie',block(x-.18,x+.18,11.8,12.2,-13.6,13.6)
        for z in range(-10,11,5):
            t = min(1,(16-abs(z))/15.8,(28-abs(x))/15.8)
            h = 11.52+9*(.48*t+.52*t*t)
            yield 'prop',block(x-.16,x+.16,12.2,h,z-.16,z+.16)
            if z:
                yield 'brace',rod([x,12.2,z],[x,h,z-np.sign(z)*3],.15)
    yield from sori(28,16,15.8,9,11.7,rows=26)
    yield 'ridge',block(-12.4,12.4,20.7,21.35,-.32,.32)
