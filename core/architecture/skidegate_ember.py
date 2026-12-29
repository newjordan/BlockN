"""Speculative Haida-inspired cedar gathering hall. Abstract relief, not clan crests."""
from math import sqrt
import numpy as np
from .woolhall import block, cut_stock


def saddle(depth=.28):
    """V-bed in fork head; dropped lands outside both shoulders resist axial slip."""
    if not 0 < depth < .45:
        raise ValueError('seat depth')
    xs = [-.85,-.52,0,.52,.85]
    ys = [14,14.55,14.81,15.25]
    zs = [-.75,-.14,.14,.75]
    fork = cut_stock(xs,[.45,13.5,*ys],zs,lambda i,j,k:
                     j<2 or i in (0,3) and not (j==3 and k==1))
    beam = cut_stock(xs[1:-1],[13.5,*ys,16],[-3,*zs,3],lambda i,j,k:
                     (j>0 or k in (0,4)) and not (j==2 and k==2))
    for m in (fork,beam):
        x,y,_ = m.vertices.T
        y[(x==0)&(y==14)] -= depth
    # Plane the upper face to full contact under the falling spars.
    x,y,_ = beam.vertices.T
    y[y==16] -= .5*x[y==16]
    yield 'fork',fork
    yield 'spine',beam
    yield 'pin',cut_stock([-1.2,*xs,1.2],ys[1:3],zs[1:3],lambda *p: True)


def slope(a,b,h,t,z,w):
    m = block(*sorted((a,b)),h,h+t,z,z+w)
    m.vertices[:,1] -= .5*(abs(m.vertices[:,0])-4)
    return m


def pole(x,z,n):
    """Stacked relief drums: fluted waist, nested ocular bosses and hooked bills."""
    for i in range(n):
        y = 4*i
        for k in range(32):
            u = (k-16)/16
            w = 1.35-.42*u*u
            yield ('char' if k<3 else 'oxide' if k<6 else 'honey'),block(x-w,x+w,y+k/8,y+(k+1)/8,z-w,z+w)
        for s in (-1,1):
            for j in range(-9,10):
                f = sqrt(1-(j/10)**2)
                for l,(r,role) in enumerate(zip((.65,.49,.28),('char','shell','char'))):
                    a = x+s*(.65-.009*j)
                    b = y+2.42+r*j/10
                    yield role,block(a-r*f,a+r*f,b,b+r/10,z-1.45-.1*l,z-1.19-.1*l)
        for k in range(14):
            w = .1+.021*k
            yield 'oxide',block(x-w,x+w,y+.88+k*.1,y+.98+k*.1,z-2.32+.012*(k-6)**2,z-1.1)
    for s in (-1,1):
        m = block(x+s*.77-.27,x+s*.77+.27,4*n,4*n+1.6,z-.6,z+.6)
        m.vertices[:,0] += s*.32*(m.vertices[:,1]-4*n)
        yield 'char',m


def members():
    yield 'shore',block(-26,26,-1,0,-47,36)
    stock = list(saddle())
    for x in (-14,-7,7,14):
        yield from pole(x,-38 if abs(x)==7 else -36,7 if abs(x)==7 else 5)
    for z in range(-30,31,6):
        for s in (-1,1):
            for x in (4*s,17*s):
                yield 'ishi',block(x-1,x+1,0,.45,z-1,z+1)
            for role,m in stock:
                yield role,m.copy().apply_transform(np.diag([s,1,1,1])).apply_translation([4*s,0,z])
            x = 17*s
            yield 'cedar',block(x-.5,x+.5,.45,8.6,z-.5,z+.5)
            m = slope(16.5*s,17.5*s,15.1,.9,z-3,6)
            m.vertices[m.vertices[:,1]<9,1] = 8.6
            yield 'plate',m
            yield from pole(4*s,z-2.1,3)
    for s in (-1,1):
        for i in range(132):
            z = -33+i*.5
            if i%3==0:
                yield 'spar',slope(3*s,21*s,16,.6,z,.28)
            for j in range(18):
                a = s*(3+j)
                yield ('bark','ash','bark','split')[(7*i+j*j+j//3)%4],slope(a,a+s,16.6,.17,z,.5)
                yield 'batten',slope(a,a+s,16.77,.09,z,.09)
        for i in range(240):
            z = i*.25-30
            yield ('honey','cedar')[i%2],block(17.7*s-.1,17.7*s+.1,0,9.55,z,z+.25)
        for i in range(144):
            x = i*.25-18
            h = min(16,18-.5*abs(x+.125))
            yield ('cedar','honey')[i%2],block(x,x+.25,4.5 if s<0 and abs(x+.125)<2 else 0,h,31*s-.13,31*s+.13)
            if s<0:
                for j in range(3):
                    y = 5+j*1.4+3.5*np.sin(x*np.pi/16)**2
                    if y+.9<h:
                        yield ('char','oxide','char')[j],block(x,x+.25,y,y+.9,-31.24,-31.13)
        for j in range(9):
            x = s*(7+j)
            yield 'base',block(x-.5,x+.5,0,.37*(j+1),-29,29)
            for k in range(29):
                for l in range(4):
                    a = x-.5+.25*l
                    yield 'board',block(a,a+.25,.37*(j+1),.37*(j+1)+.1,2*k-29,2*k-27)
    for i in range(44):
        z = -33+1.5*i
        if -6<=z<6:
            continue  # smoke slot
        yield 'bridge',block(-4,4,17.36,17.65,z,z+.28)
        for j in range(24):
            yield 'ash',block(-3+.25*j,-2.75+.25*j,17.65,17.85,z,z+1.5)
    for i in range(24):
        for s in (-1,1):
            yield 'ishi',block(-3+i*.25,-2.75+i*.25,0,.55,6*s-.25,6*s+.25)
            yield 'ishi',block(3.25*s-.25,3.25*s+.25,0,.55,-6+i*.5,-5.5+i*.5)
