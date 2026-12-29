"""Żuławy Żyto — imagined Polish rye bourse, three jettied grain lofts. Y up, m."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope


BENTS = range(-32,33,4)


def trestle(draw=.016):
    """As-driven square drifts bow toward the shoulders inside the tenons."""
    if not 0 <= draw <= .035:
        raise ValueError('draw offset')
    y = [7,7.43,7.57,8]
    z = [-.5,-.24,-.12,.12,.24,.5]
    def cheeks(x):
        return [x-.26,x-.07,x+.07,x+.26]
    def bent(m):
        _,h,w = m.vertices.T
        h[(abs(w)<.2)&(h>7.2)&(h<7.8)] -= draw
        return m
    yield 'girder',cut_stock([-10,*cheeks(-7),*cheeks(7),10],y,z,
        lambda i,j,k: not (i in (1,2,3,5,6,7) and 1<=k<=3 or i in (2,6) and j==1))
    for x in (-7,7):
        yield 'oak',bent(cut_stock([x-.45,*cheeks(x),x+.45],[.5,*y],z,
            lambda i,j,k: not j or (1<=i<=3 and 1<=k<=3 and (i,j)!=(2,2))))
        yield 'drift',bent(cut_stock(cheeks(x)[1:3],y[1:3],[-.72,*z,.72],lambda *p: True))


def diagonal(x,y,u,v,z,width=.2):
    m = block(x-width/2,x+width/2,y,v,z-.12,z+.12)
    m.vertices[:,0] += (m.vertices[:,1]-y)*(u-x)/(v-y)
    return m


def loft(h):
    def roof(x,z):
        return h-(h-15)*abs(x)/11
    for z in BENTS:
        for role,m in trestle():
            yield role,m.apply_translation([0,0,z])
        for s in (-1,1):
            x = s*7
            yield 'ishi',block(x-.8,x+.8,0,.5,z-.84,z+.84)
            for d in (-1,1):
                for j in range(4):
                    yield 'fan',diagonal(x+d*.61,4.5+j*.54,x+d*(2.68-.49*j),7,z,.32)
            for y in (.5,4.25):
                yield 'neck',cut_stock([x-.67,x-.45,x+.45,x+.67],[y,y+.25],
                    [z-.64,z-.5,z+.5,z+.64],lambda i,j,k:(i,k)!=(1,1))
            a = s*9.5
            yield 'oak',block(a-.24,a+.24,8,15.6,z-.24,z+.24)
            yield 'plate',block(a-.24,a+.24,15.6,16,z-2,z+2)
        for s in (-1,1):
            a,b = sorted((8.85*s,9.35*s))
            m = block(a,b,16.4,17,z,z+.22)
            u,v,w = m.vertices.T
            v[v>16.4] = roof(u,w)[v>16.4]-.48
            yield 'seat',m
        yield 'tie',block(-9.74,9.74,16,16.4,z-.24,z+.24)
        yield 'king',block(-.19,.19,16.4,h-.6,z-.19,z+.19)
        for s in (-1,1):
            yield 'strut',diagonal(0,16.4,s*4,roof(4,z)-.48,z,.38)
    # Longitudinal joists between girder faces, doubled at the hoist opening.
    for z in range(-36,33,4):
        for i in range(-9,10):
            if abs(i)<2 and -28<=z<28:
                continue
            w = .2 if abs(i)==2 else .11
            yield 'joist',block(i-w,i+w,7.58,8,max(-34,z+.5),min(34,z+3.5))
    for j in range(-72,72):
        z = j*.5
        yield 'ridge',block(-.21,.21,h-.6,h+.52,z,z+.5)
        for s in (-1,1):
            for i in range(22):
                a,b = sorted((s*i*.5,s*(i+1)*.5))
                yield slope('kawara' if i<21 else 'gold',a,b,z,z+.5,roof,.21)
            if j%2==0:
                yield slope('rafter',min(0,11*s),max(0,11*s),z,z+.22,lambda x,w:roof(x,w)-.48,.48)
            if -68<=j<68:
                a,b = sorted((s*9.24,s*(2 if -56<=j<56 else 0)))
                yield 'deck',block(a,b,8,8.28,z,z+.5)
                x = 9.8*s
                for k in range(14):
                    role = 'glass' if 3<=k<10 and j%8 in (2,3,4,5) else 'cream'
                    yield role,block(x-.06,x+.06,8+k*.5,8.5+k*.5,z,z+.5)
                if j%8==0:
                    yield 'frame',block(x-.16,x+.16,8,15,z-.1,z+.1)
                    yield 'frame',block(x-.22,x+.22,11,11.25,z,z+4)
    for end in (-1,1):
        z = end*34
        for i in range(-38,38):
            a = i*.25
            m = block(a,a+.25,8,9,z-.1,z+.1)
            x,y,w = m.vertices.T
            y[y>8] = roof(x,w)[y>8]-.48
            yield ('red' if i%8==0 else 'cream'),m
        for tier in range(int((h-9)/3)):
            y = 8+tier*3
            span = min(9.5,11*(h-y-.8)/(h-15))
            w = z+end*.25
            yield 'frame',block(-span,span,y,y+.3,w-.15,w+.15)
            for i in range(-int(span/2)+1,int(span/2)):
                if roof(2*abs(i)+.9,z)<y+3.5:
                    continue
                yield 'glass',block(i*2-.7,i*2+.7,y+.6,y+2.5,w-.1,w+.1)
                yield 'frame',diagonal(i*2-.9,y+.3,i*2+.9,y+3,w+end*.2)
                yield 'frame',diagonal(i*2+.9,y+.3,i*2-.9,y+3,w+end*.45)
    for z in range(-30,31,4):
        for s in (-1,1):
            x = s*5
            for k in range(6):
                yield 'bin',block(x-1.8,x+1.8,k*.26,k*.26+.26,z-1.3,z+1.3)
            for i in range(10):
                a = x-1.65+i*.33
                yield 'rye',block(a,a+.33,1.56,2.2-.12*abs(i-4.5),z-1.18,z+1.18)


def members():
    yield 'ground',block(-42,42,-2,-.5,-45,45)
    for i in range(-80,80):
        yield 'board',block(-37,37,-.5,0,i*.5,i*.5+.5)
    for x in (-23,0,23):
        for role,m in loft(37 if not x else 29):
            yield role,m.apply_translation([x,0,0])
