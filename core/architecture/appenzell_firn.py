"""Appenzell Firn — speculative spruce yodelling shell over a winter bowl, metres."""
from math import sin, cos, tan, pi
from .gondar_mesob import turn
from .kigumi import block
from .woolhall import cut_stock

A = pi/32
T = tan(pi/60)


def voussoir(flare=.14):
    """Two spruce chords and a transverse double dovetail. Local -Z is outward."""
    if not .08 <= flare <= .22:
        raise ValueError('flare')
    for role,s in [('heart',1),('sap',-1)]:
        Z = sorted([-28,-28+s*.4,-28+s*.85])
        m = cut_stock([-.39,.39],[-2,-.17,.17,2],Z,
                      lambda i,j,k: j!=1 or k==int(s>0))
        _,y,z = m.vertices.T
        ends = abs(y)>1
        y[ends] *= -z[ends]*tan(A/2)/2
        y[~ends] *= 1+flare*abs(z[~ends]+28)/(.17*.4)
        yield role,m
    key = cut_stock([-.48,.48],[-.17,.17],[-28.4,-28,-27.6],lambda *_: True)
    key.vertices[:,1] *= 1+flare*abs(key.vertices[:,2]+28)/(.17*.4)
    yield 'butterfly',key


def pitch(m,a):
    _,y,z = m.vertices.T
    y[:],z[:] = 1+y*cos(a)-z*sin(a),-12+z*cos(a)+y*sin(a)
    return m


def bay(i):
    def fan(u,v,y,h,a,b):
        m = block(u,v,y,y+h,-b,-a)
        m.vertices[:,0] *= -T*m.vertices[:,2]
        return m
    yield 'ishi',fan(-1,1,0,1,10,43)
    for k in range(16):
        angle = (k+.5)*A
        for role,m in voussoir():
            yield role,pitch(m,angle)
        # Four courses per chord. Edges follow the sector bisectors in plan.
        for j in range(4):
            row = 4*k+j
            lo = (j/2-1)*tan(A/2)
            hi = lo+.5*tan(A/2)
            for col in range(6):
                u = col/3-1
                sign = abs((i*6+col)%24-12)
                band = abs(row-43)
                cross = max(sign,band)<=6 and min(sign,band)<=1
                role = 'cream' if cross else 'red' if band<=8 else ('ice','snow','frost')[(i+col+row//3)%3]
                thick = .23+.06*(col%2) if band>8 else .25
                m = block(u,u+1/3,lo,hi,-28.85-thick,-28.85)
                m.vertices[:,1] *= -m.vertices[:,2]
                pitch(m,angle)
                m.vertices[:,0] *= -T*m.vertices[:,2]
                yield role,m
        # Continuous polygonal wind girts immediately inside the rib.
        m = pitch(block(-1,1,-.14,.14,-27.15,-26.88),angle)
        m.vertices[:,0] *= -T*m.vertices[:,2]
        yield 'girt',m
    for j in range(20):
        a = 15+j*1.08
        y = 1+(j+1)*.52
        if i%5==0:
            for k in range(2):
                yield 'tread',fan(-1,1,1,y-1-.26*(1-k),a+k*.54,a+k*.54+.54)
        else:
            yield 'terrace',fan(-1,1,1,y-1,a,a+1.08)
            for s in (-1,1):
                yield 'leg',fan(s*.7-.05,s*.7+.05,y,.4,a+.4,a+.86)
            yield 'seat',fan(-.98,.98,y+.4,.12,a+.36,a+.9)
            yield 'red' if j%4==0 else 'heartwood',fan(-.98,.98,y+.52,.4,a+.81,a+.9)
    # Gilded cowbell fringe hanging below the lip.
    yield 'strap',block(-.07,.07,25,27.9,-12.32,-12.19)
    for j in range(8):
        w = .49-.036*j
        yield 'brass',block(-w,w,24+j*.125,24.125+j*.125,-12.25-w,-12.25+w)
    yield 'clapper',block(-.1,.1,23.8,24,-12.35,-12.15)


def members():
    for i in range(-20,21):
        for role,m in bay(i):
            yield role,turn(m,i*pi/30)
    for i in range(60):
        for j in range(20):
            m = block(-1,1,0,1 if j>=16 else 1.68,-(j+1)*.5,-max(.001,j*.5))
            m.vertices[:,0] *= -T*m.vertices[:,2]
            yield ('stage','heartwood')[j%2],turn(m,i*pi/30)
