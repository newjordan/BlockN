"""Mahlet — speculative Gondarine sanctuary of four concentric lanterns. Y up, m."""
from math import sin, cos, pi, tan
import numpy as np
from .woolhall import block, cut_stock

T = tan(pi/32)


def scarf(r,h,draft=.045):
    """Stepped juniper laps with a radial draw wedge and mitred outer ends."""
    if r<8 or not .01<=draft<=.08:
        raise ValueError('insufficient shoulder')
    xs = [-r*T,-.58,-.34,-.12,.12,.34,.58,r*T]
    ys = [h+u for u in (0,.24,.34,.46,.56,.8)]
    zs = [r-.4,r+.4]
    levels = [5,1,3,3,3,4,0]
    def shape(m):
        x,_,z = m.vertices.T
        ends = np.isclose(abs(x),r*T)
        x[ends] = np.sign(x[ends])*T*z[ends]
        bore = np.isclose(abs(x),.12)
        x[bore] += np.sign(x[bore])*draft*(z[bore]-r)
        return m
    for lower,role in enumerate(('sail','sole')):
        yield role,shape(cut_stock(xs,ys,zs,lambda i,j,k:
            (j<levels[i])==bool(lower) and not (i==3 and j in (2,3))))
    yield 'draw',shape(cut_stock(xs[3:5],ys[2:5],[r-.61,*zs,r+.61],lambda *_:True))


def sector(a,b,y,h,r,s,pitch=0):
    m = block(a,b,y,h,r,s)
    x,v,z = m.vertices.T
    x *= T*z
    v += pitch*(s-z)
    return m


def lantern(r,h):
    yield from scarf(r,h)
    yield 'ishi',block(-.52,.52,.12,.57,r-.52,r+.52)
    yield 'mast',block(-.32,.32,.57,h,r-.32,r+.32)
    for y in (1,h-1.35,h-.95,h-.32):
        yield 'gold',block(-.4,.4,y,y+.15,r-.4,r+.4)
    inner = max(.64,r-7.68)
    pitch = .48 if r>8 else 1.22
    # Flat seat at the outer ring's centre, pierced light belt above next roof.
    base = h+.8-pitch*1.46
    for a in (-.72,0,.72):
        m = cut_stock([a-.105,a+.105],[0,.62],[inner,r,r+.4,r+1.46],lambda *_:True)
        x,y,z = m.vertices.T
        x *= T*z
        seat = (y==0)&(z==r+.4)
        y += h+.8+pitch*(r-z)
        y[seat] = h+.8
        yield 'rib',m
    for j in range(20):
        b = r+1.46-(r+1.46-inner)*j/20
        a = b-(r+1.46-inner)/20
        y = base+.62+pitch*(r+1.46-b)
        for i in range(r//4):
            yield ('reed','straw','honey')[(j+i)%3],sector(8*i/r-1,8*(i+1)/r-1,y,y+.16,a,b,pitch)
    for i in range(11):
        yield 'gold' if i%2 else 'red',sector(2*i/11-1,2*(i+1)/11-1,base-.27,base,r+1.39,r+1.46)
    if r<32:
        y = h-6+.8+.48*(8-.72)
        yield 'ledger',sector(-1,1,y-.36,y,r+.32,r+.72,.48)
        for s in (-1,1):
            for j in range(5):
                a = .32/(T*r)+(1-.32/(T*r))*j/5
                yield 'blue' if j%2 else 'red',sector(s*a-.025,s*a+.025,y+.88,h,r-.08,r+.08)
        yield 'gold',sector(-1,1,y+.72,y+.88,r-.12,r+.12)


def bay():
    yield 'ishi',sector(-1,1,-.68,0,.64,34)
    for i in range(67):
        yield 'board',sector(-1,1,0,.12,.64+i*.49,1.129+i*.49)
    for j in range(4):
        yield from lantern(32-j*8,7+j*6)


def screen():
    # Painted cross panels around the inner enclosure.
    for i in range(9):
        for j in range(21):
            cross = i==4 or (j%7==3 and 1<i<7)
            role = 'gold' if cross else ('blue','red','green')[j//7]
            yield role,sector(2*i/9-1,2*(i+1)/9-1,.12+j*.8,.92+j*.8,11.8,12.2)
    yield 'sill',sector(-1,1,16.92,17.42,11.68,12.32)


def members():
    stock,wall = list(bay()),list(screen())
    for i in range(32):
        a = i*pi/16
        mat = [[cos(a),0,sin(a),0],[0,1,0,0],[-sin(a),0,cos(a),0],[0,0,0,1]]
        for role,m in stock+([] if i%8 in (0,1,7) else wall):
            yield role,m.copy().apply_transform(mat)
    yield 'mast',block(-.64,.64,-.68,36.0,-.64,.64)
    yield 'gold',block(-.18,.18,36.0,40,-.18,.18)
    yield 'gold',block(-1.46,1.46,38.2,38.56,-.15,.15)
