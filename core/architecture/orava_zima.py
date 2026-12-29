"""Orava winter procession · imagined Slovak timber church, metres Y up."""
from math import pi, tan
import numpy as np
from .chichibu import spin, roundwood
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock, brace

HALF = tan(pi/8)


def crown(radius, eave):
    """Half a queen truss; local origin at the shoulder. Sliding larch tusk."""
    r = radius/2
    yield 'straining',cut_stock([.5-r,-.26,.26,1],[0,.64],[-.36,-.14,.14,.36],
                                lambda i,j,k: i!=1 or k!=1)
    post = cut_stock([-.36,-.26,-.11,.11,.26,.36],[-eave/2,0,.64,.86,1.1],
                     [-.36,-.14,.14,.36],lambda i,j,k: j==0 or
                     (k==1 and 1<=i<=3 and not (j==2 and i==2)))
    key = block(-.11,.11,.64,.86,-.68,.68)
    for m in (post,key):
        top = m.vertices[:,1]==.86
        m.vertices[top,1] += .13*m.vertices[top,2]
    yield 'queen',post
    yield 'tusk',key


def fold(r,h,rise,u,v,d,depth):
    # Facets share a valley at the octagon arris. Ridge dies into the lantern.
    x = 1+(r-1)*u
    y = h+rise*(1-u)+3*u*(1-abs(v))
    return solid(np.column_stack((x,y+d+depth*_V,x*HALF*v)))


def face(r,h,rise,door):
    w = HALF*r
    for j in range(20):
        yield 'floor',solid(np.column_stack((r*_U+.001*(1-_U),.32*(_V-1),
                                              (r*_U+.001*(1-_U))*HALF*((j+_W)/10-1))))
    for side in (-1,1):
        z = side*(w-.48)
        yield 'ishi',block(r-.9,r,0,.45,z-.44,z+.44)
        yield 'oak',block(r-.73,r-.17,.45,h-.8,z-.24,z+.24)
        yield 'knee',brace(r-.45,3,z,0,2).apply_transform(np.array([
            [1,0,0,0],[0,1,0,0],[0,-side*.58,1,side*1.74],[0,0,0,1]]))
    yield 'lintel',block(r-.7,r-.2,5,5.48,-w+.48,w-.48)
    for j in range(-22,22):
        z,t = j*w/22,(j+1)*w/22
        if not door or abs(z+t)>5:
            for k in range(10):
                yield 'log' if k%2 else 'cedar',block(r-.16,r,k*.5,k*.5+.49,z,t)
        a = h-1.12-2.6*(1-abs(z/w))
        yield 'amber' if j%4 else 'oak',block(r-.16,r,5.48,a,z,t)
        yield 'red',block(r-.19,r,a,a+.24,z,t)
        yield 'cedar',block(r-.16,r,a+.24,h-.8,z,t)
    yield 'plate',block(r-.8,r,h-.8,h-.55,-w,w)
    yield 'tie',block(.5,r,h/2-.68,h/2,-.32,.32)
    yield 'pier',block(r-.94,r-.26,0,h/2-.68,-.34,.34) if not door else block(r-.94,r-.26,5.48,h/2-.68,-.34,.34)
    for role,m in crown(r,h):
        yield role,m.apply_translation((r/2,h,0))
    for x in (r/2-.69,r/2+.69):
        y = h+rise+(3-rise)*(x-1)/(r-1)
        yield 'stool',block(x-.12,x+.12,h+.64,y-.55,-.16,.16)
    for j in range(-12,12):
        v = (j+_W)/12
        yield 'red' if j%3==0 else 'cedar',solid(np.column_stack((
            r-.19+.19*_U,h-.55+3*(1-abs(v)*.999)*_V,w*v)))
        for k in range(30):
            role = ('snow' if k in (6,23) or k==15+j%4 else
                    'copper' if j in (-1,0) else 'shake' if (j+k)%3 else 'slate')
            yield role,fold(r,h,rise,(k+_U)/30,(j+_W)/12,0,.14)
    for j in range(-6,7):
        yield 'rib',fold(r,h,rise,_U,(j+.18*(_W-.5))/6,-.55,.55)
    for k in range(6):
        for j in (-1,0):
            yield 'purlin',fold(r,h,rise,(k+.14*_U)/6,j+_W,-.79,.24)


def drum(main):
    r,h,rise = (22,26,22) if main else (10,14,11)
    yield 'king',roundwood(.56,h+rise+6,0,0,0)
    yield 'gold',block(-1.7,1.7,h+rise+4,h+rise+4.35,-.2,.2)
    for i in range(8):
        rot = spin(i*pi/4)
        for role,m in face(r,h,rise,main or i==4):
            yield role,m.apply_transform(rot)
        cap = solid(np.column_stack((.5+.5*_U,h+rise-.8+1.2*_V,(.5+.5*_U)*HALF*(2*_W-1))))
        yield 'gold',cap.apply_transform(rot)
    for s in (-1,1):
        for j in range(-int(.66*r),int(.66*r)+1):
            x,z = .36*r*s,j*1.16
            for f in (-1,1):
                a = x+f*.16*r
                yield 'leg',block(a-.09,a+.09,0,.46,z-.2,z+.2)
            yield 'pew',block(x-.2*r,x+.2*r,.46,.56,z-.24,z+.24)
            yield 'back',block(x-.2*r,x+.2*r,.56,1,z-.24,z-.14)


def members():
    yield 'snow',block(-51,51,-1,-.32,-51,51)
    yield from drum(True)
    for i in range(8):
        if i==2:
            continue
        rot = spin(i*pi/4)
        for role,m in drum(False):
            yield role,m.apply_translation((32,0,0)).apply_transform(rot)
