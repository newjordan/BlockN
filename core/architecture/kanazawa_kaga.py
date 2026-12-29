"""Kanazawa Kaga — speculative open folding-fan palace for gold beaters. Y up."""
from math import pi, tan
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock

STEP = pi/7
WIDTH = tan(STEP/2)


def fulcrum(draw=.1):
    """Hinoki fork. Opposite drive directions leave a flat 100 mm rocking land."""
    fork = cut_stock([-.79,-.52,.52,.79],[-2,0,.49],[-.45,.45],
                     lambda i,j,k: not j or i!=1)
    for p in fork.vertices:
        if abs(p[0])==.52:
            p[0] += draw*p[2]
    yield 'fork',fork
    for s in (-1,1):
        key = block(.05,.52,0,.49,-.63,.63)
        for p in key.vertices:
            p[0] = .05+.65*p[1] if p[0]<.1 else .52+draw*s*p[2]
        yield 'liner',key if s==1 else key.apply_scale([-1,1,1])


def hammer(angle):
    # Roll up onto the left arris rather than rotating through the seat.
    if not 0<=angle<=.21:
        raise ValueError('stroke')
    lift = rotation_matrix(angle,[0,0,1],[-.05,0,0])
    blade = block(-.05,.05,0,.8,-.33,.33)
    blade.vertices[:,0] *= 1+4*blade.vertices[:,1]
    yield 'blade',blade.apply_transform(lift)
    yield 'lever',block(-2.9,3.34,.8,1.14,-.33,.33).apply_transform(lift)
    yield 'mallet',block(2.66,3.34,-.5,.8,-.34,.34).apply_transform(lift)


def station(angle):
    yield from fulcrum()
    yield from hammer(angle)
    yield 'ishi',block(2.35,3.65,-2,-.61,-.65,.65)
    for j in range(11):
        yield 'gold' if j%2==0 else 'paper',block(2.56,3.44,-.61+.01*j,-.60+.01*j,-.44,.44)


def fan(a,b,u,v,y,d,slope=0,fold=0):
    """Planar trapezoidal stock; transverse fall proportional to distance from hinge."""
    m = block(u,v,0,d,a,b)
    x,h,z = m.vertices.T
    h[:] += y+slope*(z-a)+fold*(x-u)*z
    x[:] *= WIDTH*z
    return m


def hall(h):
    yield 'ishi',fan(11,57,-1,1,-1,.65)
    for i in range(115):
        yield 'board',fan(11+i*.4,11.4+i*.4,-1,1,-.35,.35)
    for j in range(12):
        z = 12+4*j
        y = h+.16*(z-10)
        for s in (-1,1):
            x = s*WIDTH*z*.85
            yield 'ishi',block( x-.4,x+.4,0,.6,z-.58,z+.58)
            yield 'hashira',block(x-.33,x+.33,.6,y-1.1,z-.33,z+.33)
            for k in range(3):
                w = min(.44+.18*k,.14*WIDTH*z)
                yield 'nuki',block(x-w,x+w,y-1.1+.2*k,y-.9+.2*k,z-w,z+w)
            yield 'brace',rod((x,y-4,z),(.49*x,y-.5,z),.15)
            if j<11:
                yield 'sill',fan(z,z+4,.85*s-.035,.85*s+.035,y-1.65,.38,.16)
                yield 'paper',fan(z+.33,z+3.67,.85*s-.005,.85*s+.005,1,4)
                for k in range(12):
                    r = z+.36+.27*k
                    yield 'renji',fan(r,r+.065,.85*s-.015,.85*s+.015,.01,5.3)
        yield 'tie',fan(z-.24,z+.24,-.96,.96,y-.5-.16*.24,.5,.16)
        for i in range(-3,4,2):
            x = WIDTH*z*i/4
            yield 'strut',block(x-.15,x+.15,y,y+.1025*z,z-.15,z+.15)
        if j>=3:
            for role,m in station(35*((j-3)%7)/1000):
                yield role,m.apply_translation((0,2,z))
    for i in range(8):
        u = i/4-1
        sign = (-1)**i
        for j in range(56):
            a = 10+j*.875
            y = h+.16*(a-10)+.34+.1025*a*(i%2)
            slope = .16+.1025*(i%2)
            for k in range(8):
                v = u+k/32
                role = 'gold' if k in (0,7) or j in (0,55) else ('jade' if sign>0 else 'indigo')
                yield role,fan(a,a+.875,v,v+1/32,y+sign*.41*a*k/32,.14,
                               slope+sign*.41*k/32,sign*.41)
            yield 'rafter',fan(a,a+.875,u,u+.25,y-.34,.34,slope,sign*.41)
            if j in (0,55):
                yield 'fascia',fan(a,a+.875,u,u+.25,y-.84,.5,slope,sign*.41)
        if sign<0:
            x = WIDTH*59*u
            y = h+.16*49+.34+.1025*59
            yield 'gold',rod((x,y,59),(x,y+3,59),.15)
            yield 'gold',rod((x,y+2,59),(x,y+2.6,59),.44)


def members():
    for i in range(-3,4):
        turn = rotation_matrix(i*STEP,[0,1,0])
        for role,m in hall(22-4*abs(i)):
            yield role,m.apply_transform(turn)
