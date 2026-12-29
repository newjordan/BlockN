"""Roto Waka — imagined Māori-inspired lakeside gathering house and canoe court.
Invented skew scarf, abstract spiral relief, not a reconstruction. Y up, metres.
"""
from math import cos, sin, pi
from .woolhall import block, cut_stock
from .aotearoa_whetu import waka


def saddle(w=.11):
    """Two staggered cross pins traverse fork cheeks and both skew ridge tongues."""
    if not .06 <= w <= .18:
        raise ValueError('pin half-width')
    h = [18,18.45-w,18.45+w,18.95-w,18.95+w,19.4]
    z = [-.9,-.4-w,-.4+w,.4-w,.4+w,.9]
    def wood(j,k):
        return (j,k) not in ((1,1),(3,3))
    yield 'fork',cut_stock([-.95,-.55,.55,.95],[17,*h],z,
        lambda i,j,k: not j or (i!=1 and wood(j-1,k)))
    for sign,role in ((1,'north'),(-1,'south')):
        m = cut_stock([-.55,0,.55],h,[-4,*z,4],lambda i,j,k:
            (k==0 if sign==1 else k==6) or (1<=k<=5 and i==(sign==1) and wood(j,k-1)))
        x,y,t = m.vertices.T
        split = (x==0)&(abs(t)<1)
        x[split] = .34*t[split]
        yield role,m
    for y,t in ((18.45,-.4),(18.95,.4)):
        yield 'pin',block(-1.2,1.2,y-w,y+w,t-w,t+w)


def pitch(m):
    m.vertices[:,1] += 20.1-.7*abs(m.vertices[:,0])
    return m


def spiral(cx,cy,z,r):
    for arm in (-1,1):
        for i in range(48):
            m = block(.12,.24,0,1,z-.16,z)
            for v in m.vertices:
                u = (i+v[1])/48
                a = u*3*pi
                d = (v[0]+.76*u)*r*arm
                v[:2] = cx+d*cos(a),cy+d*sin(a)
            yield 'shell' if i%12 else 'jade',m


def hall():
    yield 'ishi',block(-17,17,0,.7,-5,61)
    for i in range(136):
        for z in range(-5,61,3):
            yield "board",block(-17+i*.25,-16.75+i*.25,.7,1,z,z+3)
    for t in range(8):
        z = 8*t
        yield 'pou',block(-.95,.95,1,17,z-.9,z+.9)
        for role,m in saddle():
            yield role,m.apply_translation((0,0,z))
        for j in range(8):
            yield from spiral(0,2+j*2,z-.9,.89)
    for s in (-1,1):
        def stock(a,b,h,H,u,v):
            return block(*sorted((s*a,s*b)),h,H,u,v)
        yield 'plate',pitch(stock(13.65,14.35,-.7,0,-4,60))
        for z in range(-4,61,2):
            m = cut_stock(sorted([0,s,17*s]),[0,.6],[z-.22,z+.22],lambda *_: True)
            x,y,_ = m.vertices.T
            y[:] += 20.1-.7*abs(x)-.7*((x==0)&(y==0))
            yield 'heke',m
            for j in range(17):
                if z==-4:
                    continue
                yield 'shell' if j%2 else 'red',pitch(stock(j,j+1,.04,.55,z-.3,z-.22))
            if z%4==0:
                m = stock(13.65,14.35,1,19.4,z-.35,z+.35)
                x,y,_ = m.vertices.T
                y[y>10] -= .7*abs(x[y>10]).clip(min=1)
                yield 'post',m
                for j in range(5 if z in (-4,4) else 0):
                    yield from spiral(14*s,1.8+j*1.4,z-.35,.34)
        for i in range(128):
            z = -4+i*.5
            for j in range(17):
                yield 'thatch' if (i+3*j)%7 else 'reed',pitch(stock(j,j+1,.6,.88,z,z+.5))
        for z in range(4,60,4):
            yield 'wall',stock(13.86,14.14,1,8.7,z+.35,z+3.65)
            for i in range(24):
                for hand in (-1,1):
                    m = stock(13.77,13.86,1+i*.29,1.13+i*.29,z+2,z+3.65)
                    y,u = m.vertices[:,1:3].T
                    y += .56*(u-z-2)*(1 if i%8<4 else -1)+(.94 if i%8>=4 else 0)
                    u[:] = z+2+hand*(u-z-2)
                    if hand<0:
                        m.invert()
                    yield 'shell' if i%2 else 'jade',m
        for i in range(28):
            a = i*.5
            for z in (4,59):
                if 13.5<=a or (z==4 and a<3):
                    continue
                m = stock(a,a+.5,1,20.1,z-.15,z+.15)
                x,y,_ = m.vertices.T
                y[y>10] -= .7*abs(x[y>10]).clip(min=1)
                yield 'wall',m
        yield 'barge',pitch(stock(0,18,-1.1,1,-4.75,-4.22))
        for j in range(10):
            a = .9+j*1.8
            yield from spiral(s*a,20.1-.7*a,-4.75,.82)
    yield 'ridge',block(-.4,.4,20.98,21.64,-4,60)
    yield 'red',block(-1.8,1.8,18,23,-5.1,-4.75)
    yield from spiral(0,21,-5.1,1.78)


def members():
    yield from hall()
    yield 'lake',block(-34,34,-1,0,-48,-5)
    for i in (-4,-3,-2,-1,1,2,3,4):
        for role,m in waka():
            yield role,m.apply_translation((7*i,0,-66))
