"""Imagined Balinese royal pools: nine payung roofs on stepped raft decks. Y up."""
from math import pi, tan, sin, cos
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock
from .bonsho import rod

HALF = tan(pi/16)


def splice(draw=.008):
    """Square drawbore: tongue bored towards its shoulder; show the driven pin bent."""
    xs = [2,2.4,2.92,3.08,3.6,4]
    zs = [-.32,-.14,0,.14,.32]
    for tongue in (False,True):
        def keep(i,j,k):
            outer = k in (0,3)
            fork = i==0 or (i<4 and outer)
            return fork != tongue and not (i==2 and j==1)
        m = cut_stock(xs,[0,.22,.38,.6],zs,keep)
        yield ('tongue' if tongue else 'fork'),bend(m,draw)
    pin = cut_stock(xs[2:4],[.22,.38],[-.49,*zs,.49],lambda *_: True)
    yield 'pin',bend(pin,draw)


def bend(mesh,draw):
    x,y,z = mesh.vertices.T
    x[:] += draw*np.maximum(0,1-abs(z)/.32)*np.isin(x,[2.92,3.08])
    y[:] += 14-x
    return mesh


def height(r):
    return 14-r+.072*np.maximum(0,r-4)**2


def sector(a,b,y,h,left=-1,right=1):
    r = a+(b-a)*_U
    return solid(np.column_stack((r,y+h*_V,r*HALF*(left+(right-left)*_W))))


def bay():
    yield 'float',sector(.8,9,-1.5,1.2,-.75,.75)
    yield 'joist',sector(.8,10,-.3,.3,-.4,.4)
    for i in range(23):
        yield 'board',sector(.8+.4*i,1.2+.4*i,0,.18)
    for r in (2,8):
        top = float(height(r))
        yield 'pillar',block(r-.23,r+.23,.18,top-.64,-.23,.23)
        for h in (.32,.75,top-1.1,top-.85):
            yield 'gold',block(r-.26,r+.26,h,h+.1,-.26,.26)
        cap = block(r-.29,r+.29,top-.64,top-.32,-.31,.31)
        cap.vertices[:,1] += _V*(height(cap.vertices[:,0])-top)
        yield 'capital',cap
        ring = sector(r-.29,r+.29,top-.32,.32)
        ring.vertices[:,1] += height(ring.vertices[:,0])-top
        yield 'ring',ring
    yield from splice()
    for a in range(1,12):
        if a not in (2,3):
            m = block(a,a+1,0,.6,-min(.32,.18*a),min(.32,.18*a))
            m.vertices[:,1] += height(m.vertices[:,0])
            yield 'rib',m
        for j in range(10):
            m = sector(a,a+1,.6,.26,-1+.2*j,-.8+.2*j)
            m.vertices[:,1] += height(m.vertices[:,0])
            yield ('ijuk','fibre','thatch')[(j+a)%3],m
    yield 'gold',sector(11.85,12,float(height(12))-.08,.18)
    for i in range(9):
        yield 'pendant',sector(11.9,12,float(height(12))-.58-.22*(i%2),.5+.22*(i%2),
                              (i-4.3)/4.5,(i-3.7)/4.5)


def pavilion():
    yield 'mast',rod([0,-1.5,0],[0,13,0],.8)
    for j,r in enumerate((1.0,1.0,.94,.56,.42,.23)):
        yield 'gold',rod([0,13+j*.65,0],[0,13.65+j*.65,0],r)
    for j in range(16):
        c,s = cos(j*pi/8),sin(j*pi/8)
        for role,m in bay():
            m.vertices[:,[0,2]] = m.vertices[:,[0,2]] @ [[c,s],[-s,c]]
            yield role,m


def crossing(rise):
    for i in range(20):
        a = 10+.5*i
        y = .18+rise*(i+1)/20
        yield 'tread',block(-1.7,1.7,y-.22,y,a,a+.5)
        for sign in (-1,1):
            x = sign*1.45
            yield 'string',block(x-.14,x+.14,y-.74,y-.22,a,a+.5)
            yield 'rail',block(x-.08,x+.08,y+.96,y+1.14,a,a+.5)
            if i%3==0:
                yield 'baluster',block(x-.08,x+.08,y,y+.96,a+.12,a+.28)


def members():
    for j in range(3):
        z,y = 30*j,3*j
        yield 'pool',block(-45,45,-2,y-.95,z-15,z+15)
        if j:
            for k in range(45):
                a = -45+2*k
                yield 'ishi',block(a,a+2,y-3.95,y-.95,z-15.4,z-15)
        for x in (-30,0,30):
            for role,m in pavilion():
                yield role,m.apply_translation([x,y,z])
            if j<2:
                for role,m in crossing(3):
                    yield role,m.apply_translation([x,y,z])
            if x<30:
                for role,m in crossing(0):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
                    yield role,m.apply_translation([x,y,z])
