"""Gvirgvini — imagined Georgian council precinct. Chestnut smoke crowns, Y up."""
from math import pi, tan, sqrt
import numpy as np
from .woolhall import block, cut_stock, brace
from .huanghe import turn
from .garan import place

T = tan(pi/8)
RADII = [10-.55*i for i in range(15)]


def ring(r, w=.09):
    """Four double-ended mitred tongues, four socket rails, eight flush drifts.

    Cut in distance from the mitre along the receiving rail. Reflect protruding
    stock across the radial seam so its bore follows the neighbour's grain.
    """
    if r < 2 or not .05 <= w <= .13:
        raise ValueError('insufficient cheek')
    d = [0,.28-w,.28+w,.56]
    z = [r-.6,r-w,r+w,r+.6]
    for i in range(8):
        socket = i%2
        end = [1-u if socket else 1+u for u in d]
        run = [-v for v in end[::-1]]+end if not socket else [-v for v in end]+end[::-1]
        def keep(a,b,c):
            if a==3:
                return True
            return (b==1) != bool(socket) and not (a in (1,5) and c==1)
        m = cut_stock(run,[0,.24,.54,.78],z,keep)
        x,y,h = m.vertices.T
        side = np.sign(x)
        u = abs(x)-1
        x[:] = side*(T*h+np.minimum(u,0)+np.maximum(u,0)/sqrt(2))
        h[:] -= np.maximum(u,0)/sqrt(2)
        yield from turn([('socket' if socket else 'tongue',m)],i*pi/4)
        if socket:
            for s in (-1,1):
                key = block(-w,w,0,.78,r-w,r+w)
                key.vertices[:,0] += s*(T*key.vertices[:,2]-.28)
                yield from turn([('drift',key)],i*pi/4)


def sector(role,a,b,lo,hi,r,R):
    m = block(a,b,lo,hi,r,R)
    m.vertices[:,0] *= T*m.vertices[:,2]
    return role,m


def bay(door):
    for j in range(35):
        yield sector('board',-1,1,.42,.6,.32+j*.3,.62+j*.3)
    for x in (-3,3):
        yield 'post',block(x-.36,x+.36,.6,7,9.64,10.36)
        for s in (-1,1):
            yield 'brace',brace(x,5,10,s*(1.7 if s*x<0 else .85),2)
    for j in range(18):
        y = .6+j*.35
        gap = door and j<10
        for a,b in ([(-1,-.28),(.28,1)] if gap else [(-1,1)]):
            yield sector('log' if j%2 else 'honey',a,b,y,y+.35,10.39,10.59)
    for i in range(-12,12):
        for j in range(4):
            role = ['ochre','coal','red','ivory'][(int(abs(i+.5))+j)%4]
            yield sector(role,i/12,(i+1)/12,5+j*.4,5.4+j*.4,10.59,10.68)
    if door:
        for i in range(3):
            yield 'tread',block(-1.45,1.45,0,.6-.2*i,10.52+i*.35,10.87+i*.35)
    else:
        for x in (-2,2):
            yield 'leg',block(x-.14,x+.14,.6,1.1,8,8.6)
        yield 'seat',block(-2.65,2.65,1.1,1.26,7.9,8.7)
    for j,r in enumerate(RADII):
        y = 7+j*.78
        # Cantilevered eave at foot; successive courses leave a .55 m ledge.
        reach = 2.4 if not j else .96
        for i in range(-12,12):
            role = 'snow' if j%4!=0 else 'slate'
            yield sector(role,i/12,(i+1)/12,y+.78,y+.94,r+.05,r+reach)
        if not j:
            for i in range(-6,6):
                yield sector('outrigger',i/6,(i+.45)/6,7.48,7.78,10.6,12.3)
    yield sector('red',-1,1,18.7,19.2,1.8,2.34)
    yield sector('hearth',-1,1,.6,.96,1.45,1.86)


def hall():
    for i in range(8):
        yield from turn([sector('ishi',-1,1,0,.42,.32,10.6)],i*pi/4)
        yield from turn(bay(i in (2,6)),i*pi/4)
    for j,r in enumerate(RADII):
        yield from turn(ring(r),0,7+j*.78)


def members():
    stock = list(hall())
    def at(x,z,q,size):
        yield from place(((r,m.copy()) for r,m in stock),x,z,q,size)
    yield from at(0,22,0,1.8)
    for s in (-1,1):
        for i in range(3):
            yield from at(s*(36+6*i),20-24*i,int(2+s),1.08-.16*i)
