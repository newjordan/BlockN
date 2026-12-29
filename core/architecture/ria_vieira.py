"""Ría Vieira — imaginary Galician shipwrights' Camino hall. Y up, metres."""
import numpy as np
from .woolhall import block, cut_stock


def heel(draft=.07):
    """Two chestnut teeth in blind beds secured by a single long oak drift."""
    if not 0 < draft < .12:
        raise ValueError('drift breakout')
    xs = [-1,-.54,-.2,.2,.54,1]
    ys = [7,7.3,7.62,8,8.4,9]
    zs = [-.84,-.48,-.23,.23,.48,.84]
    def form(m):
        x,y,z = m.vertices.T
        y[y==8] += draft*x[y==8]
        return m
    yield 'shoe',form(cut_stock(xs,ys,zs,lambda i,j,k:not (
        (i in (1,3) and j>0 and 1<=k<=3) or (j==2 and k==2))))
    yield 'fork',form(cut_stock([-.7,*xs[1:-1],.7],ys[1:]+[10],[-.6,*zs[1:-1],.6],
        lambda i,j,k:j==4 or (i in (1,3) and 1<=k<=3 and not (j==1 and k==2))))
    yield 'drift',form(cut_stock([-1.4,*xs,1.4],ys[2:4],zs[2:4],lambda *_:True))


def loft(r,R,a,A,b,B):
    """Frame stations close up toward the keel; sheer rises at both stems."""
    m = block(r,R,a,A,b,B)
    r,t,b = np.asarray(m.vertices).T.copy()
    t *= np.pi/48
    h = np.sin(t)
    m.vertices = np.column_stack((r*np.cos(t),10+(r+4+6*(b/40)**2)*h,b*(1-.28*h)))
    return m


def shell(end):
    # Fluted scallop tympanum suspended between the two shoulders of the arch.
    for i in range(120):
        for j in range(14):
            m = block(1+j,2+j,i,i+1,0,.23)
            r,t,w = np.asarray(m.vertices).T.copy()
            a = t*np.pi/120
            m.vertices = np.column_stack((r*np.cos(a),10+1.18*r*np.sin(a),
                end*(25+.1*r*np.cos(t*np.pi/3))+w))
            yield ('gold' if j in (0,13) else ('ivory','copper','teal')[i//6%3]),m
    yield 'lintel',block(-16.3,16.3,9.25,10,end*25-.9,end*25+.9)
    for s in (-1,1):
        for i in range(4,17):
            x = s*(i+.5)
            yield 'screen',block(x-.14,x+.14,1,9.25,end*25-.16,end*25+.16)


def members():
    for b in range(-40,41,2):
        for s in (-1,1):
            x = s*17
            for role,m in heel():
                yield role,m.apply_translation((x,0,b))
            yield 'ishi',block(x-.93,x+.93,0,1.6,b-.93,b+.93)
            yield 'post',block(x-.68,x+.68,1.6,7,b-.68,b+.68)
            for y in (1.6,2,6,6.6):
                yield 'band',block(x-.74,x+.74,y,y+.17,b-.75,b+.75)
        for i in range(48):
            yield 'rib',loft(16.3,17.7,i,i+1,b-.6,b+.6)
    for b in range(-41,41):
        yield 'keel',loft(18.04,18.84,23.55,24.45,b,b+1)
        for i in range(48):
            yield 'lining',loft(17.7,17.86,i,i+1,b,b+1)
            for j in range(5):
                role = 'trim' if abs(b+.5)>39 or i in (0,47) else ('sea','slate','blue')[(i+b//4)%3]
                yield role,loft(17.86,18.04,i,i+1,b+j/5,b+(j+1)/5)
    for i in range(-40,40):
        for j in range(-17,17):
            yield ('ruby' if -3<=j<3 else 'board'),block(j,j+1,0,1,i,i+1)
        if abs(i)<23 and i%5:
            for s in (-1,1):
                for j in range(4,14):
                    x = s*(j+.5)
                    yield 'seat',block(x-.5,x+.5,1.48,1.6,i,i+.48)
                    yield 'back',block(x-.5,x+.5,1.6,2.1,i,i+.1)
                    yield 'foot',block(x-.08,x+.08,1,1.48,i,i+.48)
    for s in (-1,1):
        yield from shell(s)
        for j in range(5):
            z = s*(40.25+j*.5)
            yield 'tread',block(-8,8,0,1-.2*j,z-.25,z+.25)
