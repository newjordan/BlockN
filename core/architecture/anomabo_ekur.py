"""Anomabo: imagined Ghanaian festival canoe arsenal. Metres, Y up."""
from math import sin, cos, pi
from .garan import place
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def sling(pitch=.12):
    """Twin opposed odum tusks; individual sloped mortise ceilings."""
    yield 'tie',cut_stock([-10,-.5,.5,10],[9,10],[-.6,-.32,.32,.6],
                          lambda i,j,k:(i,k)!=(1,1))
    post = cut_stock([-.66,-.5,-.4,-.14,.14,.4,.5,.66],[6,9,10,10.4,10.8],
                     [-.48,-.32,.32,.48],lambda i,j,k:j==0 or
                     (k==1 and 1<=i<=5 and not (j==2 and i in (2,4))))
    x,y,z = post.vertices.T
    mask = y==10.4
    y[mask] += pitch*z[mask]*(2*(x[mask]>0)-1)
    yield 'sling',post
    for s in (-1,1):
        m = block(*sorted((s*.14,s*.4)),10,10.4,-1,1)
        _,y,z = m.vertices.T
        y[y==10.4] += s*pitch*z[y==10.4]
        yield 'tusk',m


def arc(i,r,R,a,b):
    m = block((i-24)*pi/48,(i-23)*pi/48,r,R,a,b)
    for v in m.vertices:
        t,d,_ = v
        v[:2] = d*sin(t),10+d*cos(t)
    return m


def canoe():
    # Loft each strake between stations, drawing the ends up into pointed stems.
    for j in range(32):
        for i in range(12):
            m = block((i-6)*.22,(i-5)*.22,0,.085,j/2-8,j/2-7.5)
            for v in m.vertices:
                t,h,z = v
                u = (z/8)**2
                v[:2] = 1.4*(1-.94*u)*sin(t),2.4+1.2*u-cos(t)+h
            yield ('indigo','sun','red','foam','board','board')[min(i,11-i)],m
    for j in range(-6,7,2):
        w = 1.31*(1-.94*(j/8)**2)
        h = 2.1+1.2*(j/8)**2
        yield 'seat',block(-w,w,h,h+.1,j-.18,j+.18)
        yield 'horse',block(-1.6,1.6,1.2,h-.7,j-.14,j+.14)
        for x in (-1,1):
            yield 'foot',block(x-.12,x+.12,1,1.2,j-.14,j+.14)


def hall():
    for j in range(-6,7):
        z = 3*j
        yield from place(sling(),0,z)
        for i in range(48):
            yield 'rib',arc(i,9.45,10,z-.25,z+.25)
        for s in (-1,1):
            x = 9.7*s
            yield 'mast',block(x-.3,x+.3,1,9,z-.3,z+.3)
            yield 'brace',timber((x,6,z),(7*s,9,z),.35)
            yield 'web',timber((8*s,10,z),(0,19.5,z),.26)
            for k in range(7):
                h = 2+.32*k
                yield ('sun','red','indigo')[k%3],block(x-.36,x+.36,h,h+.25,z-.36,z+.36)
    yield 'rail',block(-.42,.42,5.5,6,-19,19)
    for i in range(48):
        yield 'purlin',arc(i,10,10.2,-20,20)
        for j in range(80):
            band = (i+abs(j%16-8))%12
            yield ('sun' if band==0 else 'red' if band<3 else 'sea' if band<8 else 'indigo'),arc(i,10.2,10.36,j/2-20,j/2-19.5)
        for s in (-1,1):
            z = s*20
            if not i:
                yield "hub",block(-.44,.44,9.6,10.45,s*18.6-.24,s*18.6+.24)
            yield ('foam','red','sun')[i%3],arc(i,9.2,10.5,z-.15,z+.15)
            yield 'spoke',timber((0,10,s*18.6),(9.56*sin((i-23.5)*pi/48),10+9.56*cos((i-23.5)*pi/48),s*18.6),.12)
    for s in (-1,1):
        x = s*9.7
        for i in range(12):
            z = -18+3*i
            yield 'plate',block(x-.27,x+.27,8.5,9,z+.3,z+2.7)
            for k in range(9):
                a = z+.32+.26*k
                yield 'screen',block(x-.09,x+.09,1,8.5,a,a+.09)
    for x in (-5,0,5):
        for z in (-9,9):
            yield from place(canoe(),x,z)
    for i in range(176):
        z = i/4-22
        yield 'board',block(-11,11,.8,1,z,z+.25)
    for x in range(-10,11,2):
        yield 'joist',block(x-.2,x+.2,.4,.8,-22,22)
        for z in range(-21,22,3):
            yield 'pile',block(x-.24,x+.24,-3,.4,z-.24,z+.24)


def members():
    yield 'water',block(-65,65,-4,0,-65,50)
    yield from place(hall(),0,0,scale=2)
    for s in (-1,1):
        yield from place(hall(),43*s,8,scale=1.5)
        for i in range(20):
            a = s*(22+.225*i)
            yield 'tread',block(*sorted((a,a+s*.225)),1.14-.025*i,2-.025*i,-4,4)
