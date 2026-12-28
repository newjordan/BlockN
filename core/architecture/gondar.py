"""Gondar-inspired processional church, not a measured reconstruction.
Octagonal timber interpretation of concentric Ethiopian liturgical spaces.
"""
from math import pi
import numpy as np
from .huanghe import turn
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock
from .yumedono import sector, SPLAY


def soffit(r):
    return 24-.85*np.maximum(0,r-3)


def spoke():
    """Mitred hub segment, principal and transverse draw wedge at the inner face."""
    xs = [-.36,-.18,.18,.36]
    ys = [24,24.16,24.32,24.48,24.64,24.8]
    hub = cut_stock(xs,ys,[-3,-2],lambda i,j,k: i!=1 or j in (0,4))
    x,_,z = hub.vertices.T
    edge = abs(x)>.3
    x[edge] = -np.sign(x[edge])*z[edge]*SPLAY
    yield 'hub',hub
    rib = cut_stock(xs,ys,[-24,-3,-2,-1.82,-1.55],lambda i,j,k:
                    k==0 or (i==1 and 1<=j<=3 and not (k==2 and j==2)))
    rib.vertices[:,1] += soffit(-rib.vertices[:,2])-24
    key = cut_stock([-.6,-.18,.18,.6],ys[2:4],[-2,-1.82],lambda *_: True)
    for role,m in [('principal',rib),('wedge',key)]:
        x,_,z = m.vertices.T
        taper = np.isclose(z,-1.82)
        z[taper] += .09*x[taper]
        yield role,m


def arcade(r):
    top = soffit(r)-.85*.25
    yield 'ring',sector(r-.25,r+.25,top-.45,top)
    for sign in (-1,1):
        x = sign*r*.24
        yield 'pad',block(x-.52,x+.52,1.2,1.8,-r-.52,-r+.52)
        yield 'post',block(x-.29,x+.29,1.8,top-1.05,-r-.29,-r+.29)
        for i in range(3):
            w = .41+.13*i
            yield 'capital',block(x-w,x+w,top-1.05+.2*i,top-.85+.2*i,-r-.36,-r+.36)
        for d in (-1,1):
            m = block(x-.1,x+.1,top-3.1,top-.45,-r-.12,-r+.12)
            m.vertices[:,0] += d*(.29+1.08*_V)
            yield 'brace',m
        for j in range(4):
            y = 2+j*.24
            yield 'gold' if j%2 else 'red',block(x-.31,x+.31,y,y+.12,-r-.31,-r+.31)


def screens(door):
    # Painted sanctuary doors and stepped cross panels, open on four axes.
    for i in range(-3,4):
        if door and abs(i)<=1:
            continue
        x = .74*i
        yield 'blue',block(x-.37,x+.37,1.2,11,-7.5,-7.3)
        for j in range(8):
            y = 1.8+j*1.15
            for k,w in enumerate((.17,.078,.29,.078,.17)):
                yield ('gold' if (i+j)%2 else 'linen'),block(x-w,x+w,y+.14*k,y+.14*k+.14,-7.56,-7.5)
    for j in range(14):
        yield 'red' if j%2 else 'linen',sector(7.3,7.5,11+.47*j,11.47+.47*j)
    for i in range(-29,30):
        if door and abs(i)<5:
            continue
        x = .18*i
        yield 'grille',block(x-.04,x+.04,1.2,7,-14.46,-14.34)
    for y in (2,4,6.86):
        for a,b in ([(-1,-.15),(.15,1)] if door else [(-1,1)]):
            yield 'red',sector(14.46,14.6,y,y+.14,a,b)


def canopy():
    for i in range(25):
        u = (i-12)*.08
        r = 24-21*_W
        yield 'rafter',solid(np.column_stack((u*r*SPLAY+.15*(_U-.5),soffit(r)+.8+.22*_V,-r)))
    for j in range(42):
        r = 24-.5*(j+_W)
        n = 56-j
        for i in range(n):
            u = 2*(i+_U)/n-1
            yield 'kawara',solid(np.column_stack((r*SPLAY*u,soffit(r)+1.02+(.24-.08*_W)*_V,-r)))
    yield 'valance',sector(23.84,24,soffit(24)-.48,soffit(24))


def bay(door):
    for j in range(5):
        yield 'ishi',sector(.001,25-.45*j,.2*j,.2*j+.2)
    for i in range(60):
        yield 'board',sector(.001,23,1,1.2,i/30-1,(i+1)/30-1)
    for r in (7,14,21):
        yield from arcade(r)
    yield from screens(door)
    yield from spoke()
    # Tangential purlins below secondary rafters, flanking the principal.
    for radius in range(4,24,2):
        for s in (-1,1):
            r = radius-.2*_W
            x = s*(.36+(r*SPLAY-.36)*(_U if s>0 else 1-_U))
            yield 'purlin',solid(np.column_stack((x,soffit(r)+.5+.3*_V,-r)))
    yield from canopy()
    yield 'cap',sector(.001,3,24.8,25.26)
    for i in range(9):
        yield 'gold',sector(.001,2.9-.29*i,25.26+.29*i,25.55+.29*i)


def members():
    for i in range(8):
        yield from turn(bay(i%2==0),i*pi/4)
    yield 'gold',block(-.18,.18,27.87,32,-.18,.18)
    for s in (-1,1):
        yield 'gold',block(min(.18*s,1.5*s),max(.18*s,1.5*s),30,30.36,-.18,.18)
        yield 'gold',block(1.5*s-.15,1.5*s+.15,29.68,30.68,-.19,.19)
    for i in range(4):
        w = 3-.42*i
        yield 'red',block(-w,w,1.2+.22*i,1.42+.22*i,-w,w)
    yield 'linen',block(-1,1,2.08,3.4,-.8,.8)
