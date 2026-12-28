"""Bizen-inspired noborigama and six open potting lofts. Concept, metres Y up."""
from math import pi, sin, cos
import numpy as np
from .garan import slope
from .kigumi import block
from .stave import _pierced, _round_stock


def rect(a,b,c,d):
    return [(a,c),(b,c),(b,d),(a,d)]


def scissors():
    """Square oak bolt across cheek-to-cheek blades; vertical tusk outside rear face."""
    for s in (1,-1):
        ends = sorted((-5*s,2.5*s))
        outside = [(x,6+.4*s*x+h) for x,h in rect(*ends,-.25,.25)]
        yield 'blade',_pierced(outside,rect(-.12,.12,5.88,6.12),-.14*s-.14,.28)
    yield 'head',block(-.22,.22,5.78,6.22,-.45,-.28)
    # Through slot: profile ZX, extrusion along Y.
    bolt = _pierced(rect(-.28,.65,-.12,.12),rect(.28,.46,-.06,.06),5.88,.24)
    bolt.vertices[:] = bolt.vertices[:,[1,2,0]]
    yield 'bolt',bolt
    yield 'tusk',block(-.06,.06,5.63,6.37,.28,.46)


def loft():
    for z in range(-8,9,4):
        for role,m in scissors():
            yield role,m.apply_translation([0,0,z])
        for s in (-1,1):
            x = 5*s
            yield 'ishi',block(x-.39,x+.39,0,.35,z-.42,z+.42)
            yield 'post',block(x-.24,x+.24,.35,3.75,z-.28,z+.28)
            # Scribed seat over the rising heel, plumb cut beneath the principal.
            u = x-.12*s
            strut = block(u-.12,u+.12,4.25,6,z+.14*s-.14,z+.14*s+.14)
            for h,pitch in [(4.25,.4),(6,.5)]:
                mask = strut.vertices[:,1]==h
                strut.vertices[mask,1] += pitch*(5-abs(strut.vertices[mask,0]))
            yield 'strut',strut
            yield slope('principal',min(0,6*s),max(0,6*s),z-.28,z+.28,lambda x,z:8.5-.5*abs(x),.3)
    for x in range(-6,7):
        y = 8.8-.5*abs(x)
        yield 'purlin',block(x-.1,x+.1,y,y+.18,-9,9)
    for i in range(-24,24):
        x = i*.26
        for j in range(-36,36):
            z = j*.25
            yield slope('kawara',x,x+.26,z,z+.25,lambda x,z:8.98-.5*abs(x)+.045*np.maximum(abs(z)-7,0)**2,.09)
    yield 'ridge',block(-.16,.16,9.07,9.35,-9,9)
    for x in (-3,3):
        for z in range(-8,9,2):
            for s in (-1,1):
                u = x+s*.55
                yield 'rack',block(u-.06,u+.06,0,3,z-.06,z+.06)
        for j in range(5):
            y = .25+j*.57
            yield 'board',block(x-.49,x+.49,y-.09,y,-8,8)
            for k in range(30):
                z = -7.25+k*.5
                yield 'ware',_round_stock([x,y,z],[x,y+.33,z],.19)
                yield 'lip',_round_stock([x,y+.33,z],[x,y+.41,z],.12)


def chamber():
    for s in (-1,1):
        for a,b in [(0,2),(3,6)]:
            yield 'brick',block(3*s-.2,3*s+.2,0,1.6,a,b)
        yield 'brick',block(3*s-.2,3*s+.2,1.3,1.6,2,3)
        a,b = sorted((.8*s,2.8*s))
        yield 'brick',block(a,b,0,1.6,0,.36)
    yield 'brick',block(-.8,.8,1.32,1.6,0,.36)
    for j in range(12):
        for i in range(32):
            m = block(0,1,2.8,3.2,j*.5,j*.5+.5)
            angle = (i+m.vertices[:,0])*pi/32
            r = m.vertices[:,1].copy()
            m.vertices[:,0] = -r*np.cos(angle)
            m.vertices[:,1] = 1.6+r*np.sin(angle)
            yield 'clay' if (i+j)%3 else 'brick',m
    for i in range(16):
        a,b = i*pi/16,(i+1)*pi/16
        x,u = -2.8*cos(a),-2.8*cos(b)
        yield 'brick',block(x,u,1.6,1.6+2.8*sin((a+b)/2),0,.36)


def members():
    for j in range(10):
        z = j*6-30
        yield 'earth',block(-25,25,-1,j,z,z+6)
        for role,m in chamber():
            yield role,m.apply_translation([0,j,z])
        for s in (-1,1):
            for k in range(6):
                yield 'tread',block(5*s-1,5*s+1,j,j+(k+1)/6,z+k,z+k+1)
    for s in (-1,1):
        for j in range(3):
            h = 3*j+3
            yield 'terrace',block(16*s-8,16*s+8,h-3,h,-30+18*j,-12+18*j)
            for role,m in loft():
                yield role,m.apply_translation([16*s,h,-21+18*j])
    yield 'earth',block(-25,25,-1,10,30,38)
    for x in (-2,0,2):
        for s in (-1,1):
            yield 'brick',block(x+s*.75-.15,x+s*.75+.15,10,21-abs(x),30,31.8)
            yield 'clay',block(x-.6,x+.6,10 if s>0 else 13,21-abs(x),30.75+s*.75,31.05+s*.75)
