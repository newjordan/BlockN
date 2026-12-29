"""Imagined Korean naval review ground: nested red-pine frames, metres Y up."""
from math import pi, sin, cos
from .bothnia_risti import turn
from .hakama_shoro import rod
from .kigumi import block
from .woolhall import cut_stock


def fan(w=.14):
    """Nine reciprocal seats: three outward tongues under three transverse arms."""
    if not .1 <= w <= .17:
        raise ValueError('arm half-width')
    grid = [-1.32, *[d+s*w for d in (-.84,0,.84) for s in (-1,1)], 1.32]
    for d in (-.84,0,.84):
        yield 'tongue',cut_stock([d-w,d+w],[0,.28,.56],grid,
                                 lambda i,j,k: j==0 or k%2==0)
        yield 'arm',cut_stock(grid,[0,.28,.56],[d-w,d+w],
                              lambda i,j,k: j==1 or i%2==0)


def side(r,h):
    for x in range(4-r,r,4):
        yield 'ishi',block(x-.65,x+.65,0,.55,r-.65,r+.65)
        yield 'pine',rod((x,.55,r),(x,h-.42,r),.44)
        yield 'jade',block(x-1,x+1,h-.42,h,r-.48,r+.48)
        for role,m in fan():
            yield role,m.apply_translation([x,h,r])
        for d in (-.84,0,.84):
            for a in (-.84,0,.84):
                yield 'ochre',block(x+a-.21,x+a+.21,h+.56,h+.82,r+d-.21,r+d+.21)
        for y in (1,h-1.1,h-.77):
            yield 'gold',rod((x,y,r),(x,y+.12,r),.46)
    for d in (-.84,0,.84):
        q = r+d
        yield 'jade',block(-q+.2,q-.2,h+.82,h+1.2,q-.2,q+.2)
        yield 'jade',block(q-.2,q+.2,h+.82,h+1.2,q-.2,q+.2)
    # Each course runs between hip bisectors; lower roofs leave open wells.
    outer,inner = r+3, r-3 if r>8 else .45
    def panel(u,v,a,b,t,thick):
        m = block(u,v,t,t+thick,a,b)
        x,y,z = m.vertices.T
        x *= z
        y += h+1.56+.056*(outer-z)**2+.95*(x/z)**6
        return m
    bottom = block(0,1,0,1,0,1).vertices[:,1]==0
    n = 6*outer
    rows = round((outer-inner)*4)
    for j in range(-n,n):
        u = j/n
        if j%3==0:
            for d in (-.84,0,.84):
                seat = panel(u,u+.88/n,r+d-.16,r+d+.16,-.36,.04)
                seat.vertices[bottom,1] = h+1.2
                yield 'seat',seat
            yield 'beam',panel(u,u+.88/n,inner,outer,-.32,.32)
        for i in range(rows):
            step = (outer-inner)/rows
            z = inner+i*step
            yield 'kawara',panel(u,u+.998/n,z,z+step,.0,.14)
            if j%2==0:
                yield 'cap',panel(u,u+.48/n,z,z+step,.14,.09)
        yield 'fascia',panel(u,u+1/n,outer,outer+.12,-.32,.48)
    for i in range(rows):
        z = inner+i*step
        yield 'ridge',panel(.976,1,z,z+step,.23,.38)


def drum():
    yield 'pine',rod((0,4.85,-2),(0,4.85,2),3.55)
    for s in (-1,1):
        yield 'hide',rod((0,4.85,2*s),(0,4.85,2.17*s),3.58)
        yield 'scarlet',rod((0,4.85,2.17*s),(0,4.85,2.21*s),1.45)
        for j in range(64):
            a = j*pi/32
            x,y = 3.35*cos(a),4.85+3.35*sin(a)
            yield 'gold',rod((x,y,2.17*s),(x,y,2.27*s),.091)
        yield 'beam',block(-4,4,0,1.3,s*1.6-.25,s*1.6+.25)
        for x in (-3,3):
            yield 'jade',block(x-.22,x+.22,1.3,2.6,s*1.6-.25,s*1.6+.25)


def signals(j):
    for k in range(-8,9):
        x = k*4
        y = 8+4*cos(k*pi/4)**2
        yield 'ishi',block(x-.6,x+.6,-.6,.2,33.4,34.6)
        yield 'mast',rod((x,.2,34),(x,y,34),.125)
        for a in range(18):
            z = 34+.33*sin(a*pi/9)
            for b in range(6):
                role = ('scarlet','jade','gold','navy')[j] if b not in (0,5) else 'hide'
                cloth = block(x+.14*a,x+.14*(a+1),y-.6*b-.6,y-.6*b,z-.03,z+.03)
                cloth.vertices[cloth.vertices[:,0]>x+.14*a+.07,2] += 34+.33*sin((a+1)*pi/9)-z
                yield role,cloth


def members():
    yield 'apron',block(-42,42,-1,-.6,-42,42)
    for j in range(120):
        x = j*.4-24
        yield 'board',block(x,x+.397,-.6,0,-24,24)
    yield from drum()
    for j in range(4):
        for i,r in enumerate((16,12,8)):
            yield from turn(side(r,9+i*7),j*pi/2)
        yield from turn(signals(j),j*pi/2)
    yield 'ridge',block(-.5,.5,30.75,31.1,-.5,.5)
    for i in range(6):
        yield 'gold',rod((0,31.1+.45*i,0),(0,31.55+.45*i,0),.67-.1*i)
