"""Ripollès · speculative festa major hall, six inverted hanging chains, Y up."""
from math import pi, cos, sin
import numpy as np
from .kigumi import block
from .garan import slope
from .woolhall import cut_stock
from .bonsho import rod


SCALES = (3.7, 3.1, 2.65, 2.65, 3.1, 3.7)
CROWN = [-2, -1.5, -.16, .16, 1.5, 2]
NODES = [*np.arange(-8, -2, .25), *CROWN, *np.arange(2.25, 8.1, .25)]


def chain(a, x):
    return 8+a*(np.cosh(8/a)-np.cosh(np.asarray(x)/a))


def scarf(a):
    """Stopped double bevel; rectangular elm shear key driven across the low throat."""
    for role, keep in [('heel', lambda i,j: i==0 or i<4 and j<2),
                       ('nose', lambda i,j: i==4 or i>0 and j>=2)]:
        m = cut_stock(CROWN, [0,.21,.33,.45,1], [-.28,.28],
                      lambda i,j,k: keep(i,j) and not (i==2 and j in (1,2)))
        x,y,_ = m.vertices.T
        y[(abs(x)>1) & (y>=.33) & (y<1)] += .34
        y[:] += chain(a,x)
        yield role,m
    h = chain(a,.16)
    yield 'elm',block(-.16,.16,h+.21,h+.45,-.55,.55)


def rose(x,y,z):
    for i in range(24):
        t = i*pi/12
        for j in range(3):
            r = .35+j*.65
            m = block(r,r+.65,-1,1,z,z+.12)
            u,v = m.vertices[:,:2].copy().T
            v *= u*.124
            m.vertices[:,:2] = np.column_stack((x+u*cos(t)-v*sin(t),y+u*sin(t)+v*cos(t)))
            yield ('azure','gold','ruby','cream')[(i+j*2)%4],m
    yield 'gold',block(x-.24,x+.24,y-.24,y+.24,z,z+.15)


def nave(cx,a):
    def seat(x,z):
        return chain(a,x-cx)

    for z in range(-30,31,3):
        for role,m in scarf(a):
            yield role,m.apply_translation([cx,0,z])
        for l,r in zip(NODES,NODES[1:]):
            if l>=2 or r<=-2:
                yield slope('arch',cx+l,cx+r,z-.28,z+.28,seat,1)
        yield 'tie',block(cx-8,cx+8,7.42,8,z-.26,z+.26)
        for s in (-1,1):
            x = cx+5*s
            yield 'drop',block(x-.1,x+.1,8,seat(x+.1*s,z),z-.11,z+.11)
    for i,(l,r) in enumerate(zip(NODES,NODES[1:])):
        for j in range(124):
            z = j*.5-31
            tile = ('slate','blue','slate','pine')[(i+2*j+j//6)%4]
            yield slope(tile,cx+l,cx+r,z,z+.5,lambda x,z:seat(x,z)+1,.16)
        for z in (-30.44,30.28):
            yield 'screen',panel(cx,l,r,z,a)
    for z in (-30.6,30.44):
        yield from rose(cx,chain(a,0)-3.3,z)
        for i in range(-32,32):
            if not -9<=i<9:
                x = cx+i/4
                yield ('ruby' if i%2 else 'gold'),block(x,x+.25,0,7.42,z,z+.14)
        for i in range(-22,23):
            x = cx+i/4
            h = seat(x,z)-.4 if abs(i)>10 else chain(a,0)-6
            yield 'cream',block(x-.04,x+.04,8,h,z,z+.1)
    for s in (-1,1):
        for j in range(4):
            x = cx+s*(3+j)
            for k in range(-4,4):
                yield 'bench',block(x-.47,x+.47,0,.52+j*.46,6*k+.5,6*k+5.5)
    for k in range(6):
        yield 'tread',block(cx-3,cx+3,0,.35*(k+1),24+k,25+k)


def panel(cx,l,r,z,a):
    m = block(cx+l,cx+r,8,9,z,z+.16)
    top = m.vertices[:,1]>8
    m.vertices[top,1] = chain(a,m.vertices[top,0]-cx)+1
    return m


def members():
    yield 'deck',block(-49,49,-.6,0,-32,32)
    for x in range(-48,49,16):
        for z in range(-30,31,3):
            yield 'ishi',block(x-.6,x+.6,0,.8,z-.6,z+.6)
            yield 'post',block(x-.39,x+.39,.8,6.9,z-.39,z+.39)
            for s in (-1,1):
                if abs(x+s*2.6)<=48:
                    yield 'brace',rod((x,4,z),(x+s*2.6,7.42,z),.16)
        yield 'plate',block(x-.42,x+.42,6.9,7.42,-31,31)
    for i,a in enumerate(SCALES):
        yield from nave(16*i-40,a)
