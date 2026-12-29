"""Clopot — imagined Maramureș hill carillon, four echo towers and a great bell."""
from itertools import product
import numpy as np
from .woolhall import cut_stock, block, brace


CORNERS = tuple(product((-4,4),repeat=2))


def course(draft=.06):
    """Both lap shoulders follow the waist of the crossing log. Square oak dogs."""
    stations = [-5]+[c+d for c in (-4,4) for d in (-.3,-.08,.08,.3)]+[5]
    for upper in (False,True):
        for c in (-4,4):
            m = cut_stock(stations,[0,.3,.6],[-.3,-.08,.08,.3],
                          lambda i,j,k: not (i in (2,6) and k==1 or
                          j!=upper and i not in (0,4,8)))
            x,y,z = m.vertices.T
            for v in (x,z):
                center = 4*np.sign(v) if v is x else 0
                delta = v-center
                mask = (y==.3)&np.isclose(abs(delta),.3)
                v[mask] -= draft*np.sign(delta[mask])
            z += c
            if upper:
                m.vertices[:] = np.column_stack((z,y,-x))
            yield 'cross' if upper else 'oak',m
    for x,z in CORNERS:
        yield 'dog',block(x-.08,x+.08,0,.6,z-.08,z+.08)


def sector(i,j,profile,n,depth=(0,.105)):
    m = block(i,i+1,j,j+1,*depth)
    u,v,t = m.vertices.T.copy()
    a = u*2*np.pi/n
    h,r = profile(u,v)
    m.vertices[:] = np.column_stack(((r+t)*np.cos(a),h,-(r+t)*np.sin(a)))
    return m


def spire():
    def taper(u,v):
        f = (v+u/48)/81
        return .08+25*f,.24+6.8*(1-f)**1.55
    # Back each helical course with a stave; wedge-shaped foot lands on deck.
    for i in range(48):
        for j in range(80):
            yield 'lining',sector(i,j,taper,48,(-.17,0))
        def foot(u,v):
            h,r = taper(u,0)
            return v*h,r
        yield 'lining',sector(i,0,foot,48,(-.17,0))
    for j in range(80):
        for i in range(48):
            yield ('slate','ash','blue','ash','slate')[(i+3*j)%5],sector(i,j,taper,48)
    yield 'king',block(-.15,.15,0,26,-.15,.15)
    yield 'gold',block(-.09,.09,26,28,-.09,.09)
    yield 'gold',block(-.78,.78,26.83,27.01,-.09,.09)


def belfry():
    for j in range(20):
        for r,m in course():
            yield r,m.apply_translation((0,.6*j,0))
    for i in range(-14,14):
        yield 'board',block(-7,7,12,12.35,i/2,(i+1)/2)
    for side in range(4):
        def turn(m):
            for _ in range(side):
                x,y,z = m.vertices.T
                m.vertices[:] = np.column_stack((z,y,-x))
            return m
        for i in range(-4,4):
            yield 'post',turn(block(i*1.5-.17,i*1.5+.17,12.35,18,5.83,6.17))
            for s in (-1,1):
                yield 'red',turn(brace(1.5*i,16.75,6,.75*s,1.25))
        yield 'oak',turn(block(-6.25,5.75,18,18.5,5.75,6.25))
        for i in range(-36,36):
            yield 'board',turn(block(i/6,i/6+.09,12.35,13.6,6.23,6.36))
        yield 'red',turn(block(-6.4,6.2,13.6,13.76,6.2,6.4))
    yield 'oak',block(-5.75,5.75,18,18.5,-.42,.42)
    yield 'gold',block(-.22,.22,13.1,18,-.22,.22)
    yield 'bronze',block(-.4,.4,12.87,13.4,-.4,.4)
    # Flared bronze skirt and stepped sound bow
    def profile(u,v):
        return 13.5+v*.375,np.interp(v,[0,1,2,4,9,11,12],[3,3.12,2.65,2.2,1.78,1.45,.19])
    for i in range(48):
        for j in range(12):
            yield 'gold' if j in (1,4,9) else 'bronze',sector(i,j,profile,48)
    for i in range(-15,15):
        yield 'board',block(-7.5,7.5,18.5,18.8,i/2,(i+1)/2)
    for r,m in spire():
        yield r,m.apply_translation((0,18.8,0))


def members():
    yield 'hill',block(-31,31,-2,0,-31,31)
    for j in range(24):
        w = 13-j*.24
        yield 'ishi',block(-w,w,j*.22,(j+1)*.22,-w,w)
        for s in (-1,1):
            yield 'tread',block(-2,2,j*.22,(j+1)*.22,w,w+.24).apply_scale([1,1,s])
    for x,z in [(0,0),*product((-19,19),repeat=2)]:
        for r,m in belfry():
            if x:
                m.apply_scale(.72)
            yield r,m.apply_translation((x,0 if x else 5.28,z))
    for s in (-1,1):
        for j in range(12):
            x = 14+j*.94
            for i in range(-10,10):
                yield 'oak',block(x,x+.8,0,.4+j*.32,i,i+1).apply_scale([s,1,1])
                yield 'board',block(x,x+.8,.4+j*.32,.52+j*.32,i,i+1).apply_scale([s,1,1])
