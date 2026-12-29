"""Bohemian garden masquerade fantasy: turn the audience between three plays.
Metres, Y up. Sliding oak slippers on two concentric mushroom rails.
"""
from math import pi, tau, sin
from .hida_school import rotation, sector
from .krumlov import scene
from .kigumi import block
from .woolhall import cut_stock

BAY = tau/60
RADII = (9,21)


def slipper():
    """Undercut shoe with shouldered saddle, tapered transverse draw key."""
    X = [-.86,-.51,-.32,-.26,.26,.32,.51,.86]
    Y = [.44,.76,1.2,1.52,1.7,1.9,2.1,2.5]
    Z = [-.6,-.22,-.1,.1,.22,.6]

    def keep(i,j,k):
        if j<2:
            return abs(i-3)>2*j
        return j<6 and not (j>=3 and 2<=i<=4 and 1<=k<=3 or j==4 and k==2)

    shoe = cut_stock(X,Y,Z,keep)
    saddle = cut_stock(X,Y,Z,lambda i,j,k: j==6 or
                       (j>=3 and 2<=i<=4 and 1<=k<=3 and not (j==4 and k==2)))
    key = block(-1.16,1.16,1.7,1.9,-.1,.1)
    for role,m in [('shoe',shoe),('saddle',saddle),('key',key)]:
        for p in m.vertices:
            if p[1]==1.9:
                p[1] += .055*p[0]
        yield role,m


def race(r):
    for i in range(360):
        a,b = i*tau/360,(i+1)*tau/360
        yield 'stem',sector(r-.2,r+.2,0,.8,a,b)
        yield 'track',sector(r-.45,r+.45,.8,.4,a,b)
        yield 'ishi',sector(r-1,r+1,-.45,.45,a,b)


def auditorium():
    for i in range(60):
        u,v = i*BAY,(i+1)*BAY
        for r in RADII:
            if r==21 or i%2==0:
                for role,m in slipper():
                    yield role,m.apply_translation([r,0,0]).apply_transform(rotation(u))
            yield 'rim',sector(r-.68,r+.68,2.5,.58,u,v)
        yield 'joist',sector(.4,23,3.08,.6,u-.011,u+.011)
        for k in range(8):
            a = u+k*BAY/8
            yield 'board',sector(.4,23,3.68,.32,a,a+BAY/8)
        if 5<=i<25:
            continue
        for j in range(10):
            r = 5+j
            yield 'tier',sector(r,r+1,4,.18*(j+1),u,v)
            if i%5:
                h = 4.18+.18*j
                yield 'velvet',sector(r+.36,r+.92,h,.48,u,v)
                yield 'back',sector(r+.92,r+1,h,1,u,v)
        for r in (16,22):
            yield 'post',sector(r-.22,r+.22,4,32.58-.9*abs(r-18.5)-4,u-.01,u+.01)
        for j in range(5):
            h = 8+4*j
            yield 'joist',sector(14.3,23,h-.7,.45,u-.01,u+.01)
            yield 'velvet',sector(14.3,14.52,h-.48,1.35,u,v)
            for y in (h-.48,h+.12,h+.87):
                yield 'gold',sector(14.2,14.6,y,.12,u,v)
            for k in range(6):
                a = u+BAY*k/6
                yield 'board',sector(14.52,23,h-.25,.25,a,a+BAY/6)
                yield 'gold',sector(14.16,14.3,h+.24,.63,a,a+.003)
                yield 'glass',sector(22,22.11,h,3.3,a,a+BAY/6)
                yield 'frame',sector(22.11,22.24,h,3.3,a,a+.003)
            for r in (16,22):
                yield 'gold',sector(r-.32,r+.32,h+2.95,.36,u-.016,u+.016)
                yield 'tie',sector(r-.2,r+.2,h+3.31,.44,u,v)
            for r in (15,17,19):
                yield 'velvet',sector(r,r+.6,h,.48,u+.008,v-.008)
                yield 'back',sector(r+.6,r+.72,h,1,u+.008,v-.008)
        for side in (-1,1):
            for k in range(18):
                r = 18.5+side*(k+.5)*.31
                for n in range(10):
                    a = u+n*BAY/10
                    yield 'copper' if n else 'gold',sector(r-.155,r+.155,
                        33-abs(r-.155-18.5)*.9,.15,a,a+BAY/10,-side*.9)
            yield 'rafter',sector(12.92 if side<0 else 18.5,18.5 if side<0 else 24.08,
                                    32.58 if side>0 else 27.558,.42,u-.009,u+.009,-side*.9)
        yield 'ridge',sector(18.3,18.7,33,.34,u,v)


def members(angle=0,travel=0):
    for r in RADII:
        yield from race(r)
    for role,m in auditorium():
        yield role,m.apply_transform(rotation(angle))
    for j in range(3):
        rot = rotation(j*tau/3)
        for n in range(5):
            for role,m in scene(n,travel):
                yield role,m.apply_translation([0,0,28+5*n]).apply_transform(rot)
        for i in range(80):
            x = -.3*40+.3*i
            h = 19+4*sin(i*pi/80)
            yield ('velvet','jade','copper')[j],block(x,x+.3,0,h,51,51.3).apply_transform(rot)
            yield 'gold',block(x,x+.3,h,h+.4,50.8,51.4).apply_transform(rot)
