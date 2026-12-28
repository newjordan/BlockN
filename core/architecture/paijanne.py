"""Päijänne lake convocation: imaginary Finnish cruciform boat church, Y up."""
import numpy as np
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock
from .bonsho import rod


def crossing():
    """Two continuous lower bearers and two upper. Pin through upper and mast."""
    grid = sorted([s*11 for s in (-1,1)] + [s*10+t for s in (-1,1)
                   for t in (-.5,-.2,-.07,.07,.2,.5)])
    y = [10,10.42,10.65,10.79,11]
    for a in (-10,10):
        edges = [a-.5,a-.2,a+.2,a+.5]
        yield 'bearer',cut_stock(grid,y,edges,lambda i,j,k: not (
            i%6 in (2,3,4) and k==1 or j and i%6!=0))
        yield 'upper',cut_stock(edges,y,grid,lambda i,j,k: not (
            not j and k%6!=0 or k in (3,9) and j==2 or i==1 and k%6 in (2,3,4)))
        for b in (-10,10):
            zs = [b-.5,b-.2,b-.07,b+.07,b+.2,b+.5]
            yield 'mast',cut_stock(edges,[0,*y],zs,lambda i,j,k: not j or
                                   i==1 and 1<=k<=3 and (j,k)!=(3,2))
            yield 'pin',block(a-.78,a+.78,10.65,10.79,b-.07,b+.07)


def sheer(x):
    u = np.abs(x)/10
    return 25-6*u-8*u**3


def arm():
    for side in (-1,1):
        x = side*10
        for z in range(10 if side==1 else 12,41,2):
            yield 'pile',block(x-.38,x+.38,-2,-.4,z-.38,z+.38)
        yield 'plate',block(x-.32,x+.32,10.4,11,11,40)
        for z in range(14,39,4):
            yield 'post',block(x-.32,x+.32,0,10.4,z-.32,z+.32)
            for s in (-1,1):
                yield 'knee',rod((x,7,z),(x,10.4,z+s*1.9),.18)
        for j in range(116):
            z = 11+j/4
            for lo,hi in ((0,3),(8,10.4)):
                yield 'red',block(x-.11,x+.11,lo,hi,z,z+.25)
            yield 'glass',block(x-.06,x+.06,3,8,z,z+.25)
            yield 'trim',block(x-.13,x+.13,3,8,z,z+.042)
        for z in range(12,38):
            a,b = sorted([side*1.6,side*8.6])
            yield 'seat',block(a,b,.42,.54,z,z+.46)
            yield 'back',block(a,b,0,1,z+.46,z+.57)
    for j in range(-40,40):
        a,b = j/4,(j+1)/4
        for k in range(144):
            m = block(a,b,0,.14,k/144,(k+1)/144)
            x,y,z = m.vertices.T
            start = np.maximum(3,np.abs(x))
            z[:] = start+(40-start)*z
            y[:] += sheer(x)+.55
            yield ('tar','pine','tar','slate','tar')[(j*7+k*3)%5],m
        for z in range(10,41,2):
            yield slope('rib',a,b,z-.14,z+.14,lambda x,z:sheer(x),.55)
        if abs(a+.125)>1.5:
            yield 'red',block(a,b,0,9,39.6,39.94)
        else:
            yield 'trim',block(a,b,5,9,39.6,39.94)
        yield slope('gable',a,b,39.6,39.84,lambda x,z:sheer(x)-2,2)
        m = block(a,b,9,10,39.72,39.79)
        mask = m.vertices[:,1]==10
        m.vertices[mask,1] = np.maximum(9.001,sheer(m.vertices[mask,0])-2)
        yield 'glass',m
    yield 'keel',block(-.25,.25,24.4,25,3,40)
    for j in range(28):
        x = 3+j/4
        _,m = slope('groin',x,x+.25,-.23,.23,lambda u,v:sheer(u)-.65,.65)
        m.vertices[:,2] += m.vertices[:,0]
        yield 'groin',m
    for j in range(120):
        yield 'board',block(-10.5,10.5,-.4,0,10+j/4,10.25+j/4)
    # Lantern walls follow the four clipped vault heads.
    yield "ring",block(-3.74,3.74,31.6,32,2.7,3.74)
    yield "standard",block(2.7,3,22.98,31.6,2.7,3)
    yield "queen",block(9.64,9.98,11,13,9.64,9.98)
    yield "strut",rod((9.8,12,9.8),(2.85,24,2.85),.23)
    for i in range(-12,12):
        x = i/4
        yield 'trim' if i%3==0 else 'glass',block(x,x+.25,sheer(x+.125),31.6,2.78,3)
    for j in range(52):
        r = 4-j*.075
        m = block(-1,1,32+.5*j,32.5+.5*j,.88,1)
        x,y,z = m.vertices.T
        z[:] *= r-.15*(y-32-.5*j)
        x[:] *= z
        yield 'copper' if j%8 else 'gold',m


def members():
    yield 'lake',block(-55,55,-2,-1,-55,55)
    yield 'deck',block(-10,10,-.4,0,-10,10)
    yield from crossing()
    for turn in range(4):
        yield from place(arm(),0,0,turn)
    yield 'gold',block(-.14,.14,57,61,-.14,.14)
    yield 'gold',block(-1,1,59.7,59.96,-.15,.15)
