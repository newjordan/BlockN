"""Zhaoxing-inspired Dong gathering courts. Speculative nested cedar looms, Y up."""
from math import pi
import numpy as np
from .woolhall import cut_stock, block
from .dong import drum
from .huanghe import turn
from .yumedono import sector, SPLAY
from .kigumi import solid, _U, _V, _W


NODES = (-1.7,1.7)


def loom(n):
    """Thread deep rails through four continuous posts, then skewer both rails."""
    levels = [8+3*i for i in range(n)]
    heights = [1,*[h+d for h in levels for d in (0,.23,.57,.8)],levels[-1]+1]
    for x in NODES:
        for z in NODES:
            yield 'column',cut_stock([x-.46,x-.14,x+.14,x+.46], heights,
                [z-.46,z-.27,z+.27,z+.46],lambda i,j,k: not (
                    j%4 and k==1 or j%4==2 and i==1))
    for h in levels:
        for z in NODES:
            yield 'rail',cut_stock([-4,-1.84,-1.56,1.56,1.84,4],
                [h,h+.23,h+.57,h+.8],[z-.27,z+.27],lambda i,j,k:not (i%2 and j==1))
        for x in NODES:
            yield 'shuttle',cut_stock([x-.14,x+.14],[h+.23,h+.57],
                [-4,*[z+d for z in NODES for d in (-.46,-.27,.27,.46)],4],lambda *p:True)


def crown(i,n):
    h = 8+3*i
    e = 9.6 if not i else 7.3-3*i/(n-1)
    last = i==n-1
    yield 'ring',sector(3.68,3.98,h+.8,h+1.16)
    stops = [e,e*.75+.995,(e+3.98)/2,e*.25+2.985,3.98,3.68,
             *np.linspace(3.68,.29 if last else 2.55,5)[1:]]
    def panel(u,r,v):
        y = h+1.34+.43*np.maximum(3.68-r,0)**1.6
        y += 1.08*u**6*(np.maximum(r-3.98,0)/(e-3.98))**2
        return solid(np.column_stack((u*r*SPLAY,y+v,-r)))
    count = round(e*2)
    for j in range(count):
        u = 2*(j+_U)/count-1
        for a,b in zip(stops,stops[1:]):
            r = a+(b-a)*_W
            yield 'kawara',panel(u,r,.105*_V)
            if j%2==0:
                yield 'rib',panel(u+(.5-_U)/count,r,.18*(_V-1))
        yield 'gold' if j%3==1 else 'red', panel(u,e-.08*_W,.28*(_V-1))
    if not last:
        for d in (2,2.76):
            yield 'band',sector(2.6,2.82,h+d,h+d+.19)
        for j in range(12):
            yield 'screen',sector(2.65,2.74,h+2.19,h+2.76,j/6-1,(j+.48)/6-1)


def porch():
    for j in range(4):
        yield 'ishi',sector(.01,10.4-.37*j,j*.2,j*.2+.2)
    for j in range(24):
        yield 'board',sector(.01,9.28,.8,1,j/12-1,(j+1)/12-1)
    for x in (-2.14,2.14):
        yield 'shoe',block(x-.45,x+.45,1,1.44,-7.45,-6.55)
        yield 'post',block(x-.28,x+.28,1.44,8.82,-7.28,-6.72)
        for j in range(4):
            w = .36+.17*j
            yield 'red' if j%2 else 'gold',block(x-w,x+w,7.82+j*.25,8.07+j*.25,-7.36,-6.64)
        yield 'foot',block(.68*x-.1,.68*x+.1,1,1.42,-7.2,-6.8)
    yield 'bench',block(-1.69,1.69,1.42,1.58,-7.3,-6.7)
    yield 'plate',sector(6.7,7.3,8.82,9.16)


def tower(n):
    yield from loom(n)
    for role,m in drum():
        if role=="carrier":
            m.vertices[:,2] *= 1.24/1.52
        yield role,m
    for k in range(8):
        yield from turn(porch(),k*pi/4)
        for i in range(n):
            yield from turn(crown(i,n),k*pi/4)
    h = 9+3*(n-1)
    for x in NODES:
        yield 'tie',block(x-.24,x+.24,h,h+.4,-2,2)
    yield 'tie',block(-2,2,h+.4,h+.8,-.24,.24)
    yield 'spire',block(-.28,.28,h+.8,h+7,-.28,.28)
    for j in range(7):
        yield 'gold',sector(.25,.94-.09*j,h+4+j*.4,h+4.24+j*.4)
        for k in range(1,8):
            yield from turn([('gold',sector(.25,.94-.09*j,h+4+j*.4,h+4.24+j*.4))],k*pi/4)


def members():
    for x,z,n in [(0,0,11),(-23,-10,7),(23,-10,7)]:
        for role,m in tower(n):
            yield role,m.apply_translation([x,0,z])
    for j in range(80):
        for k in range(14):
            yield 'court',block(j*.8-32,j*.8-31.2,-.17,0,k*2.5-21,k*2.5-18.5)
