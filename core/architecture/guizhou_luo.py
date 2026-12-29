"""Guizhou Luo — speculative Dong-inspired drum court. Metres, Y up."""
from math import pi, cos, sin
import numpy as np
from .dong import drum
from .huanghe import turn
from .kigumi import solid, _U, _V, _W
from .woolhall import block, cut_stock
from .yumedono import sector, SPLAY

STEP = pi/4
LEVELS = 13


def wrap(m):
    """Fold the two ends around the arrises onto the adjacent octagon faces."""
    u,y,z = m.vertices.T.copy()
    x = -z*SPLAY*u
    for side in (-1,1):
        mask = side*u>1
        a = -z[mask]*SPLAY*(u[mask]-2*side)
        b = z[mask]
        x[mask] = a*cos(STEP)-b*sin(side*STEP)
        z[mask] = a*sin(side*STEP)+b*cos(STEP)
    m.vertices = np.column_stack((x,y,z))
    return m


def ties(w=.06):
    """Clockwise middle tongue enters a returning fork. A six-sided fir
    drift follows the bend of the two faces, flush to both bearing surfaces.
    """
    if not .04<=w<=.09:
        raise ValueError('drift width')
    ends = [-.21,-w,0,w,.21]
    xs = [c+d for c in (-1,1) for d in ends]
    zs = [-5.3,-4.86,-4.54,-4.1]
    yield 'tie',wrap(cut_stock(xs,[0,.22,.58,.8],zs,lambda i,j,k:
        i==4 or (not (k==1 and i in (1,2,6,7)) and ((i>4)==(j==1)))))
    yield 'drift',wrap(cut_stock([1-w,1,1+w],[0,.8],zs[1:3],lambda *p:True))


def roof(level):
    e = 13.8 if not level else 10.9-.31*level
    inner = .2 if level==LEVELS-1 else 4.85
    def panel(u,r,v):
        t = (e-r)/(e-5.3)
        h = 1+1.08*np.maximum(5.3-r,0)**1.5
        if inner<1:
            h = 1+4*(np.maximum(5.3-r,0)/5.1)**1.6
        h += 1.48*u**6*np.maximum(1-t,0)**2
        return solid(np.column_stack((u*r*SPLAY,h+v,-r)))
    n = 20
    for i in range(n):
        u = (i+_U)*2/n-1
        for j in range(8):
            r = e-(e-inner)*(j+_W)/8
            yield 'kawara',panel(u,r,.13*_V)
            if i%2==0:
                yield 'rib',panel(u+(.5-_U)/n,r,.2*(_V-1))
            if i in (0,n-1):
                yield 'gold',panel(u,r,.13+.13*_V)
        yield 'red' if i%3 else 'gold',panel(u,e-.12*_W,.28*(_V-1))


def bay():
    yield 'ishi',sector(.01,14.4,-.4,-.15)
    for i in range(40):
        yield 'board',sector(.01,14,-.15,0,i/20-1,(i+1)/20-1)
    for j in range(LEVELS):
        y = 6+3.2*j
        yield from turn(ties(),0,y)
        yield from turn(roof(j),0,y)
        foot = y-2.4 if j else 0
        yield 'post',sector(4.12,4.8,foot,y,-.18,.18)
        for side in (-1,1):
            for k in range(4):
                a = .12+k*.12
                yield 'red' if k%2 else 'gold',sector(4.11,4.81,y-.64+.16*k,y-.48+.16*k,
                                                        side*.63-a,side*.63+a)
            yield 'post',sector(4.12,4.8,foot,y-.64,side*.63-.11,side*.63+.11)
        if j<LEVELS-1:
            for k in range(17):
                yield 'screen',sector(4.55,4.66,y+.8,y+3.2,k/8.5-1,(k+.46)/8.5-1)
        # Radial outriggers carry the swept skirts beyond the ties.
        for i in range(5):
            u = (i-2)*.4
            e = 13.8 if not j else 10.9-.31*j
            brace = sector(4.8,e-.88,y-1.6,y-1.35,u-.028,u+.028)
            brace.vertices[:,1] += 1.9*(1-_W)
            yield 'brace',brace
            yield 'arm',sector(5.3,e-.12,y+.55,y+.8,u-.035,u+.035)


def flight():
    for k in range(16):
        a,b = k/8-1,(k+1)/8-1
        y = .2*(k+1)
        yield 'tread',sector(2.25,3.91,y-.2,y,a,b)
        yield 'baluster',sector(2.25,2.36,y,y+.94,a,a+.035)
        yield 'red',sector(2.24,2.37,y+.94,y+1.04,a,b)
        for r in (2.42,3.62):
            yield 'string',sector(r,r+.18,y-.62,y-.2,a,b)


def members():
    for i in range(8):
        yield from turn(bay(),i*STEP)
    for i in range(14):
        yield from turn(flight(),i*STEP,3.2*i)
    for role,m in drum():
        yield role,m.apply_translation((0,39,0))
    for x in (-1.7,1.7):
        for z in (-1.3,1.3):
            yield 'mast',block(x-.16,x+.16,0,46,z-.16,z+.16)
    yield 'gold',block(-.22,.22,48.6,52,-.22,.22)
    for i in range(8):
        for j in range(5):
            yield from turn([('gold',sector(.1,.89-.14*j,49+j*.55,49.25+j*.55))],i*STEP)
