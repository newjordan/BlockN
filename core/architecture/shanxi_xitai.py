"""Xitai — imaginary Shanxi cliff theatres, three suspended streets. Y up."""
import numpy as np
from .woolhall import block, cut_stock
from .garan import slope


def anchor(draft=.09):
    """Rock pocket, needle and shore with a plumb head, driven from -X.
    The shoulder stays horizontal despite the rake; key bears above the beam.
    """
    if not .04 <= draft <= .15:
        raise ValueError('wedge draft')
    yield 'rock',cut_stock([-2,-.4,.4,2],[-10,0,.8,14],[0,3,5],
                           lambda i,j,k:not (i==j==1 and k==0))
    yield 'foot',block(-.68,.68,-9.65,-9,-1.5,0)
    yield 'needle',cut_stock([-.4,-.19,.19,.4],[0,.8],[-10,-7.25,-6.75,3],
                             lambda i,j,k:i!=1 or k!=1)
    def drive(m):
        x,y,z = m.vertices.T
        edge = np.isclose(y,1.05)
        y[edge] -= draft*x[edge]
        return m
    shore = cut_stock([-.36,-.19,.19,.36],[-9,0,.8,1.05,1.28],
                      [-7.42,-7.25,-7.14,-6.86,-6.75,-6.58],
                      lambda i,j,k:j==0 or (i==1 and 1<=k<=3 and not j==k==2))
    shore.vertices[shore.vertices[:,1]<0,2] += 6.3
    yield 'shore',drive(shore)
    yield 'wedge',drive(cut_stock([-.66,-.19,.19,.66],[.8,1.05],[-7.14,-6.86],lambda *_:True))


def gallery(w, level):
    for x in range(-w,w+1,4):
        for role,m in anchor():
            yield role,m.apply_translation((x,0,0))
        yield 'red',block(x-.12,x+.12,1.6,2.93,-9.8,-9.56)
        yield 'gold',block(x-.15,x+.15,2.93,3.11,-9.83,-9.53)
        if x==w:
            continue
        for z in (-9.5,-8,-6,-4,-2,-.4):
            yield 'sill',block(x,x+4,.8,1.4,z-.18,z+.18)
        landing = (level<2 and x==(8 if level==0 else -12)) or (level>0 and x==(40 if level==1 else -44))
        for i in range(16):
            a = x+i/4
            yield 'board',block(a,a+.25,1.4,1.6,-10,0)
            if i%2 and not landing:
                yield 'gold',block(a-.04,a+.04,1.84,2.73,-9.72,-9.64)
        if landing:
            continue
        for y in (1.72,2.73):
            yield 'red',block(x+.12,x+3.88,y,y+.12,-9.77,-9.59)


def theatre(c,w,h):
    for x in range(c-w,c+w+1,4):
        yield 'tie',block(x-.22,x+.22,h,h+.4,-8,-.5)
        yield 'red',block(x-.17,x+.17,h+.4,h+3.825,-4.42,-4.08)
        for z in (-7,-1.5):
            yield 'pad' ,block(x-.44,x+.44,1.6,1.96,z-.44,z+.44)
            yield 'red',block(x-.26,x+.26,1.96,h,z-.26,z+.26)
            for i in range(3):
                y = h+.4+i*.44
                u = .4+i*.55
                yield 'jade',block(x-u,x+u,y,y+.2,z-.15,z+.15)
                for a in (x-u+.17,x+u-.17):
                    yield 'gold',block(a-.14,a+.14,y+.2,y+.44,z-u*.68,z+u*.68)
        if x==c+w:
            continue
        yield 'plaster',block(x+.26,x+3.74,1.6,h,-1.64,-1.36)
        for z in (-7,-1.5):
            yield 'jade',block(x+.26,x+3.74,h-.66,h,z-.17,z+.17)
            for i in range(13):
                a = x+.5+i*.25
                yield 'gold',block(a-.07,a+.07,h-.48,h-.18,z-.24,z-.17)
        if abs(x+2-c)>4:
            for i in range(18):
                a = x+.3+i*.2
                yield 'sill',block(a-.038,a+.038,1.6,h-.66,-7.06,-6.94)
            for i in range(10):
                b = 1.6+i*(h-2.4)/9
                yield 'red',block(x+.26,x+3.74,b,b+.09,-7.14,-7.06)
        else:
            for i in range(16):
                a = x+.25*i
                yield 'tread',block(a,a+.25,1.6,2,-6.7,-1.8)
            for a in (x+.65,x+3.35):
                yield 'gold',block(a-.04,a+.04,h-1.3,h-.66,-7.06,-6.94)
                yield 'silk',block(a-.27,a+.27,h-2.1,h-1.3,-7.27,-6.73)
                yield 'gold',block(a-.19,a+.19,h-2.2,h-2.1,-7.19,-6.81)
    for z in (-7,-1.5):
        yield 'red',block(c-w-1.5,c+w+1.5,h+1.72,h+2,z-.21,z+.21)
    def curve(x,z):
        r = abs(z+4.25)
        return h+2+.14*(r-2.75)**2-.36*(r-2.75)+.16*np.maximum(abs(x-c)-w,0)**2
    yield 'sill',block(c-w-2,c+w+2,h+3.825,h+4.025,-4.42,-4.08)
    for i in range((2*w+4)*5):
        a = c-w-2+i*.2
        for j in range(18):
            z = -8.5+j*4.25/9
            yield slope('tile' if i%4 else 'glaze',a,a+.199,z,z+4.25/9,curve,.16 if i%4 else .26)
            if not i%3:
                yield slope('rafter',a,a+.14,z,z+4.25/9,lambda x,z:curve(x,z)-.22,.22)
        yield slope('ridge',a,a+.2,-4.42,-4.08,curve,.64)


def stair(s):
    for j in range(120):
        a,b = sorted((s*(10+.25*j),s*(10.25+.25*j)))
        m = block(a,b,1.4+.2*j,1.8+.2*j,-12,-10)
        edge = np.isclose(m.vertices[:,1],1.4+.2*j) & (s*m.vertices[:,0]>10.125+.25*j)
        m.vertices[edge,1] += .2
        yield 'tread',m
    for z in (-11.85,-10.15):
        for y,depth in ((1.07,.33),(2.7,.11)):
            yield slope('red',*sorted((s*10,s*40)),z-.09,z+.09,
                        lambda x,z:y+(s*x-10)*4/5,depth)
        for j in range(30):
            a = s*(10.125+j)
            yield 'gold',block(a-.05,a+.05,1.8+j*.8,2.8+j*.8,z-.05,z+.05)
    for x,y in ((9,1.6),(41,25.6)):
        yield 'board',block(s*x-1,s*x+1,y-.2,y,-12,-10)


def members():
    for i,w in enumerate((48,44,44)):
        y = 10+i*24
        def street():
            yield from gallery(w,i)
            yield from theatre(0,12,8)
            for s in (-1,1):
                yield from theatre(s*28,8,6)
            if i<2:
                yield from stair(1-2*i)
        for role,m in street():
            yield role,m.apply_translation((0,y,0))
