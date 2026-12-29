"""Gauja midsummer song bowl. Imagined Latvian timber bandshells, metres Y-up.
Quarter-ellipse ribs and woven belt soffits; geometry, not an acoustic simulation.
"""
from math import pi, sin, cos
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def heel():
    """Blind fork with two transverse locks, each split on a 1:16 diagonal."""
    xs = [-.68,-.23,.23,.68]
    ys = [4.8,5,5.18,5.42,6]
    zs = [-.58,-.4,-.16,.16,.4,.58]
    for mid,role in enumerate(('fork','root')):
        yield role,cut_stock(xs,ys,zs,lambda i,j,k:
                            (i==1 and j>0)==mid and not (j==2 and k in (1,3)))
    for z in (-.28,.28):
        for top in (False,True):
            key = block(-.88,.88,5.18,5.42,z-.12,z+.12)
            x,y,_ = key.vertices.T
            mask = _V==int(not top)
            y[mask] = 5.3+x[mask]/16
            yield 'elm' if top else 'oak',key


def polar(a,r,y):
    return solid(np.column_stack((r*np.sin(a),y,r*np.cos(a))))


def sector(a,b,r,s,y,h):
    return polar(a+(b-a)*_U,r+(s-r)*_W,y+h*_V)


def skin(n,l,r,b,t,d,h):
    # u runs across one scallop. d is the layer offset from the rib axis.
    u = l+(r-l)*_U
    v = (b+(t-b)*_V)*pi/2
    depth = d+h*_W
    rise = 33-3*abs(n)-6*u*u
    return polar(.28*n+.14*u,30+(22+depth)*np.cos(v),6+(rise+depth)*np.sin(v))


def shell(n):
    for i in range(-3,4):
        a = .28*n+.04*i
        def place(m):
            x,_,z = m.vertices.copy().T
            m.vertices[:,0] = x*cos(a)+(52+z)*sin(a)
            m.vertices[:,2] = (52+z)*cos(a)-x*sin(a)
            return m
        yield 'ishi',place(block(-.9,.9,-.5,.4,-.9,.9))
        yield 'pier',place(block(-.68,.68,.4,4.8,-.58,.58))
        for role,m in heel():
            yield role,place(m)
        for j in range(48):
            yield 'rib',skin(n,i*2/7-.031,i*2/7+.031,j/48,(j+1)/48,-.58,1.16)
    for j in range(48):
        for i in range(7):
            yield 'lath',skin(n,i*2/7-1,(i+1)*2/7-1,j/48,(j+.24)/48,.58,.21)
        for i in range(84):
            # Repeating eight-point wool-belt motif worked in two woods and red stain.
            x,y = abs(i%12-5.5),abs(j%12-5.5)
            star = max(x,y)<=4.5 and (min(x,y)<1 or x==y or x+y<4)
            role = 'amber' if x+y==1 else 'madder' if star else 'birch' if (i+j)%3 else 'lime'
            yield role,skin(n,i/42-1,(i+1)/42-1,j/48,(j+1)/48,.79,.09)
    for i in range(84):
        yield 'gold',skin(n,i/42-1,(i+1)/42-1,1,1.015,-.72,1.51)
    for k in range(14):
        a = .28*n+.02*k-.14
        for j in range(24):
            yield 'tread',sector(a,a+.02,27+j,28+j,-.5,1+.21*j)


def members():
    for n in range(-4,5):
        yield from shell(n)
    for k in range(96):
        yield 'lawn',sector(k*pi/48,(k+1)*pi/48,.01,60,-.8,.3)
    for k in range(64):
        a = pi-1.28+.04*k
        for j in range(36):
            r,y = 15+j,.23*j
            yield 'terrace',sector(a,a+.04,r,r+1,-.5,.5+y)
            if k%8 in (0,7):
                continue
            for s in (.006,.032):
                yield 'leg',sector(a+s,a+s+.002,r+.35,r+.65,y,.39)
            yield 'bench',sector(a,a+.04,r+.25,r+.75,y+.39,.08)
