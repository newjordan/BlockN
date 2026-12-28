"""Owari festival rōmon study: three diminishing waves of pegged cypress."""
from math import cos, pi
import numpy as np
from .kigumi import block
from .woolhall import cut_stock


TIERS = ((18,10,10),(12,8,19),(6,6,28))  # half width, half depth, spring


def wave(r,x):
    u = abs(x)/r
    return (2+r/10)*(1+cos(pi*min(1,u/.84)))/2 + .58*max(0,(u-.84)/.16)**2


def bend(m,r,h):
    # Shared half-metre chords: even the ends of the pegs follow the soffit.
    x,y,_ = m.vertices.T
    stations = np.arange(-r,r+.5,.5)
    y[:] += h+np.interp(x,stations,[wave(r,v) for v in stations])
    return m


def bow(r,h):
    """Stagger the middle ply by half a billet; every lap has a square drift."""
    for j,role in enumerate(('soffit','heart','back')):
        ends = sorted({-r,r,*np.arange(-r+1.5*(j==1),r,3)})
        for a,b in zip(ends,ends[1:]):
            holes = np.arange(a+.75,b,1.5)
            xs = sorted({*np.arange(a,b+.5,.5),*(holes-.09),*(holes+.09)})
            m = cut_stock(xs,[j*.24,(j+1)*.24],[-.32,-.09,.09,.32],
                          lambda i,j,k: k!=1 or not any(abs(xs[i]-p+.09)<1e-6 for p in holes))
            yield role,bend(m,r,h)
    for p in np.arange(-r+.75,r,1.5):
        yield 'drift',bend(block(p-.09,p+.09,-.14,.72,-.09,.09),r,h)


def lantern(x,y,z):
    yield 'cord',block(x-.025,x+.025,y-.4,y,z-.025,z+.025)
    for i in range(11):
        w = .22+.15*cos((i-5)*pi/11)
        yield 'rim' if i in (0,10) else 'paper',block(x-w,x+w,y-.51-i*.11,y-.4-i*.11,z-w,z+w)


def seated(x,z,w,depth,base,top,r,h,upper):
    # Divide at every change of pitch; keep the opposite bearing level.
    xs = sorted({x-w,x+w,x,*[x+s for s in (-.5,.5) if w>.5]})
    m = cut_stock(xs,[base,top],[z-depth,z+depth],lambda *_: True)
    a,b,_ = m.vertices.T
    mask = b==(top if upper else base)
    stations = np.arange(-r,r+.5,.5)
    b[mask] = h+np.interp(a[mask],stations,[wave(r,v) for v in stations])
    return m


def tier(r,d,h,foot):
    for z in range(-d,d+1,2):
        for role,m in bow(r,h):
            yield role,m.apply_translation([0,0,z])
        if abs(z)<d:
            yield 'tie',block(-r+1,r-1,h-2,h-1.4,z-.26,z+.26)
            for x in range(-r+1,r,2):
                yield 'strut',seated(x,z,.15,.16,h-1.4,h,r,h,True)
        if abs(z)==d:
            for x in range(-r+1,r,2):
                yield from lantern(x,h+wave(r,x),z)
        if abs(z)>d-2 or (z%4 and abs(z)!=d-2):
            continue
        for s in (-1,1):
            for u in range(r-2,0,-6):
                x = s*u
                base = foot(x)
                if h==10:
                    yield 'ishi',block(x-.59,x+.59,0,.45,z-.59,z+.59)
                else:
                    yield 'shoe',seated(x,z,.59,.59,base,base+.45,r+6,h-9+.86,False)
                yield 'post',block(x-.38,x+.38,base+.45,h-4.1,z-.38,z+.38)
                for j in range(3):
                    y = h-4.1+j*.6
                    w = .67+.38*j
                    yield 'masu',block(x-.48,x+.48,y,y+.18,z-.48,z+.48)
                    yield 'hijiki',block(x-w,x+w,y+.18,y+.39,z-.26,z+.26)
                    yield 'arm',block(x-.27,x+.27,y+.39,y+.6,z-w,z+w)
                for y in (base+.49,h-4.38):
                    yield 'gold',block(x-.41,x+.41,y,y+.2,z-.41,z+.41)
    for s in (-1,1):
        for u in range(r-2,0,-6):
            x = s*u
            yield 'keta',block(x-.21,x+.21,h-2.3,h-2,-d-.32,d+.32)
            for z in (-d,d):
                yield 'strut',seated(x,z,.2,.17,h-2,h,r,h,True)
    for i in range(-2*r,2*r):
        a = i/2
        for k in range(-3*d-2,3*d+2):
            z = k/3
            yield 'kawara',bend(block(a,a+.5,.72,.86,z,z+1/3),r,h)
        for s in (-1,1):
            z = s*(d+.51)
            for role,y,t in [('gold',0,.09),('fascia',.09,.49),('gold',.58,.14)]:
                yield role,bend(block(a,a+.5,y,y+t,z-.19,z+.19),r,h)
    peak = h+wave(r,0)+.86
    yield 'ridge',block(-.29,.29,peak,peak+.46,-d-1,d+1)
    for s in (-1,1):
        for j in range(8):
            w = .38-j*.04
            z = s*(d+.65+j*j*.017)
            yield 'gold',block(-w,w,peak+.46+j*.2,peak+.66+j*.2,z-w,z+w)


def members():
    yield 'court',block(-26,26,-3.5,0,-10.72,19)
    for j,(r,d,h) in enumerate(TIERS):
        yield from tier(r,d,h,lambda x: 0 if not j else h-9+wave(r+6,x)+.86)
    for i in range(14):
        yield 'tread',block(-18,18,-3.5,-.25*i,-11.4-.68*i,-10.72-.68*i)
