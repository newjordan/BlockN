"""Winter dance palace · speculative Zakopane style, metres Y up.
Each square has four roof planes meeting on diagonal valley timbers.
"""
from math import sin, cos, pi
import numpy as np
from .kigumi import block
from .woolhall import cut_stock
from .bonsho import rod


def saddle(hand):
    """Skew through tongue with a rising key roof. Leave beam butt ends square."""
    xs = [-.4,-.18,.18,.4]
    beam = cut_stock(xs,[0,1],[-2.5,-.26,.26,2.5],lambda i,j,k: i!=1 or k!=1)
    foot = cut_stock([-.6,-.18,.18,.6],[-.6,0,1,1.25,1.55],[-.39,-.26,-.12,.12,.26,.39],
                     lambda i,j,k: j==0 or i==1 and 0<k<4 and not (j==2 and k==2))
    for role,m in [('ridge',beam),('shoe',foot),('key',block(-.78,.78,1,1.25,-.12,.12))]:
        x,y,z = m.vertices.T
        sel = abs(z)<2
        z[sel] += hand*.42*x[sel]
        sel = y==1.25
        y[sel] += .14*x[sel]
        yield role,m


def roof_height(x,z):
    return 38-2*min(abs(x),abs(z))


def shingles():
    # On valley squares switch the triangulation so the crease follows the low pair.
    for i in range(-40,40):
        for j in range(-40,40):
            m = block(i*.375,(i+1)*.375,0,.19,j*.375,(j+1)*.375)
            # Match the upper diagonal to the soffit (stock box uses opposite diagonals).
            if i==j or i+j==-1:
                m.faces[[7,9]] = [[3,7,6],[3,6,2]]
            if (i<0)==(j<0):
                m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]+[(i-j)*.375,(i+j+1)*.375]
            x,y,z = m.vertices.T
            y[:] += 38-2*np.minimum(abs(x),abs(z))
            yield ('snow','ice','slate','ice')[(min(i,-i-1,j,-j-1)+((i+j)%3==0))%4],m


def truss(t,n):
    hand = 1 if t>0 else -1
    for role,m in saddle(hand):
        yield role,m.apply_translation((0,35-1.7*n,t))
    yield 'king',block(-.34,.34,8-.6*n,34.4-1.7*n,t-.24,t+.24)
    d = abs(t)
    yield 'collar',block(-d,d,37-2*d,37.5-2*d,t-.22,t+.22)
    for s in (-1,1):
        a,b = sorted((0,s*d))
        m = block(a,b,-.5,0,t-.2,t+.2)
        m.vertices[:,1] += 38-2*abs(m.vertices[:,0])
        yield 'rafter',m
        yield 'strut',rod((0,18-d*.65,t),(s*d,37-2*d,t),.16)


def front():
    for i in range(-60,60):
        m = block(i/4,(i+1)/4,7.99,9,15,15.16)
        x,y,_ = m.vertices.T
        top = y>8
        y[top] = 38-2*abs(x[top])
        yield 'honey' if i%3 else 'pine',m
        if not -10<=i<10:
            yield 'glass' if i%4 else 'pine',block(i/4,(i+1)/4,0,7.4,15,15.14)
    for i in range(33):
        a = (i-16)*.031
        r = 27/(cos(a)+2*abs(sin(a)))
        yield 'ray',rod((0,10,15.27),(r*sin(a),10+r*cos(a),15.27),.11)
    for s in (-1,1):
        yield 'trim',rod((s*15,8,15.35),(0,38,15.35),.31)
        yield 'horn',rod((s*2,34,15.35),(-s*1.8,41.6,15.35),.19)
        for i in range(12):
            x = s*(3+i)
            yield 'lace',rod((x,7.4,15.26),(x+s*.5,6.4,15.26),.1)
            yield 'lace',rod((x+s*.5,6.4,15.26),(x+s,7.4,15.26),.1)
    for i in range(24):
        a = i*pi/12
        yield 'red' if i%2 else 'lace',rod((0,13,15.53),(3*cos(a),13+3*sin(a),15.53),.34)
    yield 'spire',rod((0,36,15.35),(0,44,15.35),.2)


def orient(parts,n,x,z):
    for role,m in parts:
        for _ in range(n):
            m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
        yield role,m.apply_translation([x,0,z])


def members():
    yield 'deck',block(-47,47,-.8,0,-32,32)
    for x in range(-45,46,5):
        for z in range(-30,31,5):
            if (x+45)%30 and z%30:
                continue
            yield 'ishi',block(x-.75,x+.75,0,.8,z-.75,z+.75)
            yield 'post',block(x-.43,x+.43,.8,7.4,z-.43,z+.43)
            if x<45 and z%30==0:
                yield "ledger",block(x,x+5,6.8,7.4,z-.34,z+.34)
                yield 'tie',block(x,x+5,7.4,8,z-.34,z+.34)
            if z<30 and (x+45)%30==0:
                yield 'tie',block(x-.34,x+.34,7.4,8,z,z+5)
    for x in (-30,0,30):
        for z in (-15,15):
            yield from orient(shingles(),0,x,z)
            for n in range(2):
                for i in range(-3,3):
                    t = 5*i+2.5
                    yield from orient(truss(t,n),n,x,z)
                    yield from orient([('base',block(-15,15,7.4-n*.6,8-n*.6,t-.23,t+.23))],n,x,z)
            for a in (-1,1):
                for b in (-1,1):
                    yield 'valley',rod((x,37.3,z),(x+15*a,7.6,z+15*b),.42)
                for j in range(4):
                    for k in (-1,1):
                        yield 'seat',block(x+a*(8+j)-.4,x+a*(8+j)+.4,0,.6+.45*j,z+6*k-4,z+6*k+4)
            yield from orient(front(),0 if z>0 else 2,x,z)
            if x:
                yield from orient(front(),1 if x>0 else 3,x,z)
