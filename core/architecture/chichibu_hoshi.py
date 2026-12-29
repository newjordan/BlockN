"""Chichibu Hoshi — imagined seven-star night parade, external roof hoists. Y up, m."""
from math import pi, cos, sin
import numpy as np
from .akita import rod
from .chichibu import roundwood, spin
from .garan import place
from .nagahama import roof
from .woolhall import block, cut_stock


def guide():
    """Two-station mast, sliding box and captive dovetail bolt (pull toward +X)."""
    x = [-.8,-.4,.4,.8]
    z = [-.8,-.4,-.15,.15,.4,.8]
    stem = cut_stock(x[1:3],[3,8.84,9.16,11.84,12.16,12.7],z[1:-1],
                     lambda i,j,k: k!=1 or not j%2)
    sleeve = cut_stock(x,[8.3,8.84,9.16,9.7],z,lambda i,j,k:
                       not (i==1 and 1<=k<=3 or j==1 and k==2))
    bolt = block(-.9,1.2,8.84,9.16,-.15,.15)
    for role,m in [('mast',stem),('collar',sleeve),('bolt',bolt)]:
        v = m.vertices
        for h in (9,12):
            mask = np.isclose(abs(v[:,2]),.15)&np.isclose(v[:,1],h+.16)
            v[mask,2] *= 1.4
        yield role,m


def chassis(cloth):
    for z in (-4,0,4):
        yield 'axle',block(-5.6,5.6,1.15,1.65,z-.25,z+.25)
        for s in (-1,1):
            wheel = roundwood(1.4,.64,0,-.32,0,.36)
            wheel.vertices[:] = wheel.vertices[:,[1,2,0]]
            yield 'wheel',wheel.apply_translation([s*5,1.4,z])
    for i in range(-4,5):
        yield 'runner',block(i-.24,i+.24,1.65,2.8,-6,6)
    for i in range(48):
        yield 'board',block(-5.6,5.6,2.8,3,i/4-6,i/4-5.75)
    for s in (-1,1):
        yield 'tie',block(-2.6,2.6,7.6,8,s*4-.19,s*4+.19)
        yield 'tie',block(s*3-.19,s*3+.19,7.6,8,-3.6,3.6)
        for j in range(36):
            z = (j-18)*.2
            h = 6.6+.45*cos(j*pi/9)
            yield cloth,block(s*3-.06,s*3+.06,h,7.6,z,z+.2)
            yield 'gold',block(s*3-.06,s*3+.06,h-.1,h,z,z+.2)
    for side in range(4):
        rot = spin(side*pi/2)
        a,b = (5.4,5.8) if not side%2 else (5.8,5.4)
        for i in range(-20,20):
            x = a*i/20
            yield 'red',block(x-.05,x+.05,3,4.3,b-.06,b+.06).apply_transform(rot)
        yield 'gold',block(-a,a,4.3,4.45,b-.09,b+.09).apply_transform(rot)
    # Taiko cradle and hide drum
    for x in (-.9,.9):
        yield 'stand',block(x-.16,x+.16,3,5.72-(1.28**2-.74**2)**.5,-1,1)
    for z,r,h in [(-.75,'red',1.5),(-.86,'paper',.11),(.75,'paper',.11)]:
        m = roundwood(1.28,h,0,z,0)
        m.vertices[:] = m.vertices[:,[2,0,1]]
        yield r,m.apply_translation([0,5.72,0])


def lanterns(cloth):
    yield 'beam',block(-6,6,12.65,13,-5.96,-5.64)
    for i in range(-11,12):
        x = i*.5
        for j in range(2+int(2.99*cos(i*pi/11)**2)):
            y = 12.65-.75*(j+1)
            yield 'sill',block(x-.13,x+.13,y+.65,y+.75,-5.93,-5.67)
            yield 'paper' if (i+j)%4 else cloth,roundwood(.218,.65,x,y,-5.8)
            yield 'ink',block(x-.12,x+.12,y,y+.06,-5.94,-5.66)


def canopy(cloth):
    for s in (-1,1):
        for x in (-3,3):
            yield 'red',block(x-.31,x+.31,9.7,13,4.6*s-.19,4.6*s+.19)
            yield 'brace',rod((x,10.5,4.57*s),(x,12.9,5.8*s),.21)
        yield 'plate',block(-6,6,13,13.45,4.57*s-.3,4.57*s+.3)
        yield from place(lanterns(cloth),0,0,0 if s<0 else 2)
    for x in range(-6,7):
        yield 'joist',block(x-.13,x+.13,13.45,13.72,-6.5,6.5)
        for j in range(-9,10):
            z = j*.68
            yield 'coffer',block(x-.5,x+.5,13.72,14,z-.34,z+.34)
    for z in (-6,0,6):
        for i in range(-5,6):
            h = 14+5*(1-abs(i)/7)**1.55+.6*(z/7)**8-.28
            yield 'red',block(i-.12,i+.12,14,h,z-.11,z+.11)
    yield from roof(7,7,14,5,30,30)
    for z in (-7,7):
        yield "gold",rod((0,16.25,z*6/7),(0,16.25,z),.34)
        for j in range(16):
            a = pi*j/8
            yield 'gold',rod((0,16.25,z),(1.42*sin(a),16.25+1.42*cos(a),z),.13)
        yield 'sun',rod((0,16.25,z-.18),(0,16.25,z+.18),1.2)


def float_unit(cloth='plum'):
    yield from chassis(cloth)
    for x in (-3,3):
        for z in (-4,4):
            yield from place(guide(),x,z)
    yield from canopy(cloth)


def members():
    yield 'street',block(-59,59,-.32,0,-9,39)
    for i in range(-3,4):
        yield from place(float_unit(('plum','red','jade','blue')[abs(i)]),17*i,10*abs(i))
