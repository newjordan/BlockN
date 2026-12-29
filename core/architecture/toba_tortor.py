"""Toba Tortor — imagined Batak highland dance court, Y up, metres.
Eight radial ruma galleries. Rattan represented as closed flat bands after tying.
"""
from math import pi, tan
from .kartli_bani import rotate
from .woolhall import cut_stock, block


def cradle(w=.08):
    """Rebated ridge bears on a slotted crosshead. Two ties thread four eyes."""
    if not .05 <= w <= .12:
        raise ValueError('strap thickness')
    x = [-.5-w,-.5,.5,.5+w]
    z = [-.6,-.4,-.24,.24,.4,.6]
    yield 'head',cut_stock([-2,*x,2],[-1,-.4,0],z,lambda i,j,k:
                           not (i==2 and j or i in (1,3) and k in (1,3)))
    yield 'comb',cut_stock([-.5,.5],[-.8,-.4,.6],[-1,-.6,.6,1],
                           lambda i,j,k: j or k!=1)
    for a in (-.4,.24):
        yield 'rattan',cut_stock(x,[-1-w,-1,.6,.6+w],[a,a+.16],
                                 lambda i,j,k: i!=1 or j!=1)


def crest(z):
    u = abs(z-36)
    i = int(u//4)
    return 17+.88*(i*i+(2*i+1)*min(1,max(0,(u-4*i-1)/2)))


def panel(x0,x1,z0,z1):
    m = block(x0,x1,0,.21,z0,z1)
    for v in m.vertices:
        t = (abs(v[0])-.65)/8.35
        v[1] += 7+(crest(v[2])-6.25)*(1-t)**1.35
    return m


def gallery():
    for z in range(24,49,4):
        h = crest(z)
        for role,m in cradle():
            yield role,m.apply_translation((0,h,z))
        yield 'cap',block(-.65,.65,h+.68,h+1,z-1,z+1)
        if z<48:
            for role,x,y,b in [('ridge',.5,-.8,.6),('cap',.65,.68,1)]:
                m = block(-x,x,h+y,h+b,z+1,z+3)
                m.vertices[:,1] += (crest(z+4)-h)*(m.vertices[:,2]-z-1)/2
                yield role,m
        yield 'sill',block(-8,8,2.8,3.4,z-.35,z+.35)
        for s in (-1,1):
            for x in (3.6*s,7*s):
                yield 'ishi',block(x-.6,x+.6,0,.5,z-.6,z+.6)
                yield 'post',block(x-.35,x+.35,.5,2.8,z-.35,z+.35)
            leg = block(-.32,.32,3.6,h-1,z-.32,z+.32)
            leg.vertices[:,0] += s*(3.6-2.3*(leg.vertices[:,1]-3.6)/(h-4.6))
            yield 'trestle',leg
            yield 'post',block(s*7-.28,s*7+.28,3.6,7,z-.28,z+.28)
    for i in range(64):
        x = i/4-8
        yield 'board',block(x,x+.25,3.4,3.6,23,49)
    for i in range(18):
        yield 'tread',block(-1.6,1.6,.2*i,.2*i+.2,17.6+i*.3,17.9+i*.3)
    for s in (-1,1):
        yield 'nuki',block(s*7-.25,s*7+.25,7,7.4,23,49)
        for i in range(96):
            z = 24+i/4
            yield 'slat',block(s*7-.08,s*7+.08,3.6,6.5,z,z+.19)
        for i in range(52):
            z = 23+i/2
            for j in range(18):
                a,b = sorted(s*(.65+8.35*k/18) for k in (j,j+1))
                role = ('red','ivory','red','black')[j%4] if i in (0,1,50,51) else ('thatch','reed')[i%3==0]
                yield role,panel(a,b,z,z+.5)
        for z in (23,49):
            for i in range(32):
                x = s*(.65+i*.25)
                top = 7+(crest(z)-6.25)*(1-(abs(x)-.65)/8.35)**1.35
                yield 'black',block(x-.125,x+.125,7,top,z-.1,z+.1)
                for k in range(8):
                    y = 7+(top-7)*k/8
                    yield ('ivory','red','red','gold')[(i//3+k)%4],block(x-.12,x+.12,y,y+(top-7)/14,z-.16,z+.16)


def bank():
    for i in range(10):
        r = 10+i*.75
        for j in range(-12,12):
            if -3<=j<3:
                continue
            m = block(j,j+1,0,.32*(i+1),r,r+.75)
            m.vertices[:,0] *= m.vertices[:,2]*tan(pi/8)/12
            yield 'bench' if i%2 else 'seat',m


def members():
    yield 'ground',block(-51,51,-.6,-.2,-51,51)
    for i in range(-102,102):
        yield 'earth',block(i/2,(i+1)/2,-.2,0,-51,51)
    for i in range(8):
        for stream in (gallery(),bank()):
            for role,m in stream:
                yield role,rotate(m,i*pi/4)
