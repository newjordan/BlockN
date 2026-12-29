"""Chichibu Sode: imagined night theatre floats, swinging sunrise screens. Y up, m."""
from math import pi, sin
import numpy as np
from .akita import rod
from .chichibu import spin, roundwood
from .garan import place
from .kigumi import block
from .nagahama import roof
from .woolhall import cut_stock


def pintle(angle):
    """Square captive pin, tapered head key and independently turning bored cheek."""
    grid = [-.62,-.24,.24,.62]
    for r,y in [('bed',-.74),('lintel',.4)]:
        yield r,cut_stock(grid,[y,y+.34],grid+[1.28],lambda i,j,k: (i,k)!=(1,1))
    pin = cut_stock([-.43,-.24,.24,.43],[-.96,-.74,.74,.92,1.12],[-.43,-.24,-.1,.1,.24,.43],
                    lambda i,j,k: not j or (i==1 and 1<=k<=3 and (j,k)!=(2,2)))
    key = block(-.86,.86,.74,.92,-.1,.1)
    for m in (pin,key):
        v = m.vertices
        top = np.isclose(v[:,1],.92)
        v[top,1] += .075*v[top,0]
    yield 'pin',pin
    yield 'key',key
    ring = roundwood(.62,.8,0,-.4,0,.344)
    v = ring.vertices
    d = abs(v[:,[0,2]]).max(axis=1)
    outer = d>.4
    v[outer] *= np.column_stack((.62/d[outer],np.ones(outer.sum()),.62/d[outer]))
    yield 'eye',ring.apply_transform(spin(angle))


def screen(angle,cloth):
    for y in (0,4):
        for role,m in pintle(angle):
            yield role,m.apply_translation([0,y,0])
    def panel():
        for y in (0,4):
            yield 'arm',block(.62,9,y-.28,y+.28,-.24,.24)
        for j in range(9):
            x = .84+j
            yield 'gold',block(x-.06,x+.06,.28,3.72,-.16,.16)
        for i in range(40):
            x = .84+i*.2
            for j in range(16):
                h = j*.215+.28
                wave = 4+2*sin(i*.39)+sin(i*.9)
                role = ('indigo','foam')[j+1>=wave] if j<wave else (
                    'sun' if (i-22)**2+(j-8)**2<35 else cloth)
                yield role,block(x,x+.2,h,h+.215,-.19,-.16)
    for role,m in panel():
        yield role,m.apply_transform(spin(angle))


def tower(levels,angle,cloth):
    for z in (-5,0,5):
        yield 'axle',block(-6,6,1.35,1.85,z-.26,z+.26)
        for s in (-1,1):
            wheel = roundwood(1.6,.6,0,-.3,0,.37)
            wheel.vertices[:] = wheel.vertices[:,[1,2,0]]
            yield 'wheel',wheel.apply_translation([s*5,1.6,z])
    for i in range(-4,5):
        yield 'runner',block(i-.21,i+.21,1.85,3.2,-8,8)
    for k in range(levels):
        a,y = 7-.65*k,3.2+8*k
        for j in range(48):
            yield 'board',block(-a,a,y,y+.3,a*(j/24-1),a*((j+1)/24-1))
        for side in range(4):
            rot = spin(side*pi/2)
            b = a-1.5
            for i in range(-3,3):
                x = b*i/3
                yield 'red',block(x-.22,x+.22,y+.3,y+7.4,b-.22,b+.22).apply_transform(rot)
                for j in range(4):
                    w,h = .31+j*.17,y+6.6+j*.2
                    yield 'gold',block(x-w,x+w,h,h+.2,b-.25,b+.25).apply_transform(rot)
                for s in (-1,1):
                    yield 'brace',rod((x,y+5.4,b),(x+s*.86,y+7.4,b),.16).apply_transform(rot)
            for h in ((y+7.4,) if side==2 else (y+7.4,y+1.5)):
                yield 'red',block(-a,a,h,h+(.6 if h>y+2 else .15),a-.29,a).apply_transform(rot)
            yield 'nuki',block(-a,a,y+7.4,y+8,b-.24,b+.24).apply_transform(rot)
            for i in range(0 if side==2 else 32):
                x = a*((i+.5)/16-1)
                yield 'gold',block(x-.045,x+.045,y+.3,y+1.5,a-.18,a-.09).apply_transform(rot)
            for i in range(16):
                x = a*((i+.5)/8-1)
                for h,r,t in [(6.95,'sill',.45),(6.1,'paper' if i%3 else 'sun',.85),(6,'sill',.1)]:
                    yield r,block(x-.27,x+.27,y+h,y+h+t,a-.28,a).apply_transform(rot)
        for s in (-1,1):
            for r,m in screen(angle,cloth):
                if s<0:
                    m.apply_scale([-1,1,1])
                yield r,m.apply_translation([s*(a-1.5),y+1.3,-a])
        if k<levels-1:
            for side in range(4):
                for j in range(36):
                    x = a*(j/18-1)
                    yield 'kawara',rod((x,y+8,a-.65),(x*1.22,y+7.3,a+1.4),a/17).apply_transform(spin(side*pi/2))
    top = y+8
    yield from roof(a+2,a+2,top,5,32,28)
    for z in (-a-2,a+2):
        for s in (-1,1):
            for i in range(15):
                def curve(j):
                    return (s*(a+2)*j/15,top+.65+5*(1-j/15)**1.55,z)
                yield 'gold',rod(curve(i),curve(i+1),.26)


def members():
    yield 'street',block(-108,108,-.4,0,-19,17)
    for i,n in enumerate((3,4,5,5,4,3)):
        yield from place(tower(n,(i%3)*pi/6,('jade','red','plum')[i%3]),36*i-90,0)
