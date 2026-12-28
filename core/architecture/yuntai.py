"""Cloud terrace audience palace. Metres, Y up, ascent along +Z."""
from math import atan2
from core.architectural_geometry import extrude_profile
from . import taihedian, xuankong
from .garan import place
from .kigumi import block
from .kyozo import turn
from .taiko import drum


def fan():
    """Local +X follows the hip. Opposed open housings, not overlapping bars."""
    for i in range(3):
        x,h,w = .28*i,.36*i,.56+.17*i
        yield 'socket',block(x-.13,x+.13,h,h+.12,-.13,.13)
        # Lower half continuous on the cantilever; upper on the transverse arm.
        a,b = -.24,x+.44
        radial = extrude_profile([(a,0),(b,0),(b,.24),(x+.1,.24),(x+.1,.12),
                                  (x-.1,.12),(x-.1,.24),(a,.24)],.2)
        yield 'cantilever',radial.apply_translation([0,h+.12,0])
        cross = extrude_profile([(-w,0),(-.1,0),(-.1,.12),(.1,.12),(.1,0),
                                 (w,0),(w,.24),(-w,.24)],.2)
        cross.vertices[:] = cross.vertices[:,[2,1,0]]*[-1,1,1]+[x,h+.12,0]
        yield 'transom',cross
        if i==2:
            break
        for s in (-1,1):
            z = (w-.12)*s
            yield 'earcup',block(x-.1,x+.1,h+.36,h+.48,z-.1,z+.1)
            yield 'outrigger',block(x-.21,x+.18,h+.48,h+.6,z-.08,z+.08)


def music():
    for role,m in xuankong.gallery():
        if role in ('panel','silk','lattice','altar','stupa'):
            continue
        x,y,z = m.bounds.mean(0)
        if abs(x)>9 and role in ('dou','ang','gong','cheek','wing','ear','returnarm','packer'):
            continue
        yield role,m
    for s in (-1,1):
        for t in (-1,1):
            for role,m in turn(fan(),atan2(-t,s)):
                yield role,m.apply_translation([10*s,5,-5+3.5*t])
    for x in range(-8,9,4):
        yield from place(drum(),x,-5,scale=.88)


def trestle():
    for x in range(-10,11,4):
        for z in (-13,-9,-5,-1):
            yield 'plinth',block(x-.54,x+.54,0,.6,z-.54,z+.54)
            yield 'leg',block(x-.3,x+.3,.6,10.8,z-.3,z+.3)
            if x<10:
                for i in range(3):
                    h = 1+3*i
                    yield 'strut',block(x+.3,x+3.7,h,h+.28,z-.16,z+.16)
                    brace = block(x+.3,x+3.7,h+.28,h+.58,z-.12,z+.12)
                    brace.vertices[:,1] += (brace.vertices[:,0]-x-.3)*2.42/3.4
                    if i%2:
                        brace.vertices[:,0] = 2*x+4-brace.vertices[:,0]
                        brace.invert()
                    yield 'sway',brace
                yield 'strut',block(x+.3,x+3.7,10,10.28,z-.16,z+.16)
        yield 'summer',block(x-.28,x+.28,10.8,11.2,-14,0)


def members():
    for role,m in taihedian.members():
        yield role,m.apply_translation([0,10,0])
    for j in range(47):
        x = -47+j*2
        yield 'ishi',block(x,x+2,0,10,-34 if abs(x+1)<8 else -30,30)
    for s in (-1,1):
        a,b = sorted((47*s,51*s))
        yield "ishi",block(a,b,0,10,-8,8)
    yield "ishi",block(-8,8,0,10,30,34)
    for j in range(50):
        z = -50+.32*j
        yield 'tread',block(-6,6,0,.2*(j+1),z,z+.32)
        for s in (-1,1):
            x = 5.8*s
            yield 'newel',block(x-.12,x+.12,.2*(j+1),.2*(j+1)+1,z+.04,z+.28)
    for x in (-33,33):
        yield from place(trestle(),x,-30)
        for role,m in music():
            yield role,m.apply_translation([x,11.6,-30])
