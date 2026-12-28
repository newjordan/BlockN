"""Imagined Aizu pilgrimage precinct. Concentric up/down lanes meet at the summit."""
from math import cos, sin, tau
from .hida_school import rotation, sector
from .kigumi import block
from .woolhall import cut_stock

BAY = tau/32
LINES = (8.5,12,15.5)


def saddle():
    """Three dropped stringer heels in one transverse housing, one long draw rail.

    Local z is fractional half-bay. The chord map keeps all radial cuts planar.
    """
    x = [7.35, *(r+d for r in LINES for d in (-.24,.24)), 16.65]
    y = [-1.02,-.78,-.67,-.55,-.44,-.16]
    z = [-1,-.23,-.16,-.05,.05,.16,.23,1]
    def housed(i,j,k):
        return i%2 and j>=1 and 2<=k<=4
    yield 'saddle',cut_stock(x,y,z,lambda i,j,k: 1<=k<=5 and j<4 and
                              not housed(i,j,k) and (j,k)!=(2,3))
    for r in LINES:
        yield 'stringer',cut_stock([r-.24,r+.24],y,z,lambda i,j,k:
                                    j==4 or (housed(1,j,k) and (j,k)!=(2,3)))
    yield 'draw',block(7.2,16.8,-.67,-.55,-.05,.05)


def place(m,i):
    r,y,z = m.vertices.T.copy()
    m.vertices[:,0] = r*cos(BAY/2)
    m.vertices[:,2] = r*z*sin(BAY/2)
    m.vertices[:,1] = y+.3*(i+.5)+.15*z
    return m.apply_transform(rotation((i+.5)*BAY))


def path():
    stock = list(saddle())
    for i in range(160):
        for role,m in stock:
            yield role,place(m.copy(),i)
        for j in range(24):
            a = j/12-1
            for lane,r in [('ascent',8),('return',12)]:
                yield lane,place(block(r,r+4,-.16,0,a,(j+1)/12-1),i)
        for r in (8.1,12,15.9):
            for j in range(6):
                a = (j+.5)/3-1
                yield 'pale',place(block(r-.057,r+.057,0,1.12,a-.033,a+.033),i)
            for h in (.44,1.12):
                yield 'rail',place(block(r-.09,r+.09,h,h+.1,-1,1),i)
    for i,h in [(0,48),(-1,0)]:
        a = i*BAY
        yield 'landing',sector(8,16,h-.32,.32,a,a+BAY)
        yield 'tie',sector(7.3,16.7,h-.92,.6,a+.08,a+.12)
        for j in range(24):
            r = 8+j/3
            if h or j in (0,12,23):
                yield 'guard',sector(r,r+.12,h,1.25,a+BAY-.01 if h else a,.01+(a+BAY if h else a))
            if not h:
                for k in range(7):
                    yield 'approach',sector(r,r+1/3,-1.2,.15*(7-k),a-.04*(k+1),a-.04*k)


def eaves(inner,outer,h,pitch,n):
    for i in range(n):
        a,b = tau*i/n,tau*(i+1)/n
        yield 'rafter',sector(inner,outer,h-.35,.35,a,a+.28*tau/n,pitch)
        for k in range(16):
            r = inner+(outer-inner)*k/16
            yield 'cap' if i%4==0 else 'kawara',sector(r,r+(outer-inner)/16,
                h+pitch*(r-inner),.26 if i%4==0 else .15,a,b,pitch)


def shrine():
    for j in range(8):
        a = tau*j/8
        yield 'ishi',sector(.3,7,-1.6,.4,a,a+tau/8)
        yield 'post',sector(4,4.5,-1.2,9.2,a-.05,a+.05)
        yield 'nuki',sector(.25,5.8,7.45,.55,a-.035,a+.035)
        yield 'sill',sector(4,4.5,8,.42,a,a+tau/8,-.45)
        yield 'joist',sector(.3,5,-1.2,.78,a-.03,a+.03)
        yield 'board',sector(.3,5,-.42,.42,a,a+tau/8)
    yield 'shinbashira',block(-.32,.32,-1.6,12.8,-.32,.32)
    yield from eaves(.32,7,10.426,-.45,64)


def members():
    yield from path()
    for j in range(32):
        a,b = j*BAY,(j+1)*BAY
        q = (a+b)/2
        yield 'ishi',sector(.6,23,-1.65,.45,a,b)
        for r,top in [(7.35,59),(16.65,54)]:
            yield 'post',sector(r-.32,r+.32,-1.2,top+1.2,q-.32/r,q+.32/r)
            yield 'plate',sector(r-.36,r+.36,top,.72,a,b)
        for k in range(5):
            h = 6.8+9.6*k
            yield 'nuki',sector(16.4,18.6,h-.6,.6,q-.014,q+.014)
            yield 'bracket',sector(17.8,18.5,h,.62,a,b,-.4)
            yield 'fascia',sector(20.8,21,h-1.32,.56,a,b)
            if not (k==0 and j in (30,31,0)):
                for t in range(7):
                    u = a+t*BAY/7
                    yield 'renji',sector(17,17.14,h-6.8,6.8,u,u+.008)
                yield 'sill',sector(17,17.2,h-6.8,.32,a,b)
        yield 'nuki',sector(.55,18,53.4,.6,q-.012,q+.012)
    for k in range(5):
        yield from eaves(17,21,7.64+9.6*k,-.4,192)
    yield from eaves(.7,23,63.6,-.54,256)
    yield 'shinbashira',block(-.72,.72,-1.65,71,-.72,.72)
    for j in range(9):
        r = 1.8-.13*j
        yield 'gold',block(-r,r,64+j*.75,64.28+j*.75,-r,r)
    for x in (-22,22):
        for z in (-22,22):
            for role,m in shrine():
                yield role,m.apply_translation([x,0,z])
