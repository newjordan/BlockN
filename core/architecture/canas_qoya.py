"""Canas, Peru: Inka-tradition grass bridge and two renewal sheds.
Interpretation, not a survey of Q'eswachaka. Square packed fibre and
split pinned timber shoes are modelling/design choices. X along gorge crossing.
"""
import numpy as np
from .garan import slope
from .kigumi import block
from .stave import _round_stock as pole
from .woolhall import cut_stock


LINES = (-.675,-.225,.225,.675)
DYES = ('honey','straw','ochre')


def bed(x):
    # Tangent seats: adjacent parabolic tangents intersect midway between shoes.
    u = .4*np.round(x/.4)
    return 8+(2*u*x-u*u)/81


def shoe(w=.04):
    """Four half-channels in each jaw; five through drifts between them."""
    if not .025<=w<=.06:
        raise ValueError('drift width')
    pins = np.arange(-2,3)*.45
    zs = sorted([-1,1]+[z+d for z in pins for d in (-w/2,w/2)] +
                [z+d for z in LINES for d in (-.075,.075)])
    for role,ys,lip in [('sole',[-.12,-.025,0],1),('cap',[0,.025,.12],0)]:
        yield role,cut_stock([-.08,-w/2,w/2,.08],ys,zs,
            lambda i,j,k:not (i==1 and k%4==1 or j==lip and k%4==3))
    for z in pins:
        yield 'drift',block(-w/2,w/2,-.15,.12,z-w/2,z+w/2)


def braid(i,z,h):
    """Exchange adjacent lanes only after lifting clear. Six bays return identity."""
    order = [0,1,2]
    for j in range(i%6):
        a = j%2
        order[a:a+2] = order[a:a+2][::-1]
    a = i%2
    x = (i-45)*.4
    xs = np.array([0,.08,.14,.2,.26,.32,.4])+x
    for lane,color in enumerate(order):
        lift = (1 if lane==1 else -1) if lane in (a,a+1) else 0
        shift = (1 if lane==a else -1) if lift else 0
        m = cut_stock(xs,[-.025,.025],[-.025,.025],lambda *_:True)
        v = m.vertices
        v[:,1] += h+bed(v[:,0])+lift*np.interp(v[:,0],xs,[0,0,.04,.04,.04,0,0])
        v[:,2] += z+.05*(lane-1)+shift*np.interp(v[:,0],xs,[0,0,0,.025,.05,.05,.05])
        yield DYES[color],m


def lodge(x):
    for j in range(-5,6):
        z = j*1.8
        for s in (-1,1):
            yield 'post',pole((x+s*3,12,z),(x+s*3,15,z),.15)
            yield 'knee',pole((x+s*3,14,z),(x+s*2,15,z),.09)
            yield 'rafter',pole((x+s*3.9,13.85,z),(x,19.7,z),.12)
        yield 'tie',pole((x-3.25,15,z),(x+3.25,15,z),.15)
        yield 'king',pole((x,15,z),(x,19.5,z),.12)
    yield 'ridge',pole((x,19.5,-10),(x,19.5,10),.16)
    for s in (-1,1):
        for j in range(1,14):
            u = j*.3
            yield 'lath',pole((x+s*u,19.98-1.5*u,-10),(x+s*u,19.98-1.5*u,10),.06)
            for k in range(100):
                b = -10+.2*k
                lo,hi = sorted((x+s*(u-.3),x+s*u))
                yield slope(DYES[(k*7+j*k+j)%3],lo,hi,b,b+.199,
                            lambda t,_:20.1-1.5*abs(t-x),.22+.02*(k%4))
        for k in range(-90,90):
            if abs(k)>12:
                yield 'reed',pole((x+s*3.16,12,k*.1),(x+s*3.16,14.8,k*.1),.049)


def members():
    yield 'river',block(-21,21,-6,-5,-20,20)
    for s in (-1,1):
        for j in range(17):
            for k in range(-5,5):
                edge = 18-.48*j+.3*abs(k+.5)+.14*((j+k)%3)
                a,b = sorted((s*edge,s*30))
                yield ('rock','cliff','shale')[(j+2*k)%3],block(a,b,11-j,12-j,k*3,k*3+3)
        yield from lodge(s*25)
        for z in (*LINES,-1.08,1.08):
            h = 1.5 if abs(z)>1 else 0
            yield 'anchor',pole((18*s,12+h,z),(20*s,11.7,z),.085)
            yield 'stake',pole((20*s,10,z),(20*s,12.4 if h else 12,z),.14)
    for i in range(91):
        x = (i-45)*.4
        for role,m in shoe():
            m.vertices[:,0] += x
            m.vertices[:,1] += bed(m.vertices[:,0])
            yield role,m
        if i==90:
            break
        for z in LINES:
            yield from braid(i,z,0)
            for a,b in ((.08,.2),(.2,.32)):
                yield slope('runner',x+a,x+b,z-.06,z+.06,lambda t,_:bed(t)+.07,.05)
        for s in (-1,1):
            yield from braid(i,s*1.08,1.5)
            for t in (0,.4):
                yield 'web',pole((x,bed(x),s*.99),(x+t,bed(x+t)+1.5,s*1.08),.018)
        for j in range(10):
            u = x+j*.04
            yield slope(('rush','mat')[j%2],u,u+.039,-.92,.92,lambda t,_:bed(t)+.12,.047)
