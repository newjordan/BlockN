"""Hoshi no kawa: imagined Sendai Tanabata palace. Static display, Y up, metres."""
from math import pi, cos, sin
import numpy as np
from .akita import rod
from .garan import place
from .kigumi import block, solid, _U, _V, _W, tokyo
from .woolhall import cut_stock


def spider():
    """Half-lapped hinoki spiders, keyed at right angles through the hanging spindle."""
    grid = [-1.5,-.4,-.18,-.08,.08,.18,.4,1.5]
    levels = [-.4,-.28,-.14,0,.14,.28,.4]
    def dress(m):
        x,y,z = m.vertices.T
        for h,d in ((-.14,z),(.28,x)):
            mask = np.isclose(y,h)
            y[mask] += .11*np.clip(d[mask],-.59,.59)
        return m
    # Only cut the taper inside the key width; extend its plane across adjacent
    # grid cells but never out to the tips of the transverse member.
    for flip in (False,True):
        def keep(i,j,k):
            if flip:
                i,k = k,i
            return not (2<=i<=4 and 2<=k<=4 or 1<=i<=5 and (j<3 if flip else j>=3)
                        or i==3 and j==(4 if flip else 1))
        axes = (grid[1:-1],levels,grid) if flip else (grid,levels,grid[1:-1])
        # Short axis is indexed from zero, unlike the common seven-cell grid.
        yield 'upper' if flip else 'lower',dress(cut_stock(*axes,lambda i,j,k:keep(i+flip,j,k+(not flip))))
    yield 'shaft',dress(cut_stock(grid[2:-2],[-.66,*levels,2],grid[2:-2],
                                  lambda i,j,k:not (j==2 and i==1 or j==5 and k==1)))
    yield 'draw',dress(block(-.08,.08,-.28,-.14,-.59,.59))
    yield 'lock',dress(block(-.59,.59,.14,.28,-.08,.08))


def reel(seed,length):
    yield from spider()
    colors = ('coral','jade','saffron','plum','snow','azure')
    for side in range(4):
        def face():
            for j in range(12):
                a = -1.5+.25*j
                yield 'gilt' if j%3==0 else 'lacquer',block(a,a+.25,-.57,.57,-1.64,-1.5)
            for y in (-.57,.44):
                yield 'band',block(-1.64,1.64,y,y+.13,-1.72,-1.64)
            for j in range(6):
                x = (j-2.5)*.5
                yield 'bamboo',rod((x,-.57,-1.57),(x,-1.3,-1.57),.045)
                for k in range(14):
                    t = (k+1-_V)/14
                    z = -1.57+.025*(2*_W-1)-.18*np.sin(8*t+j)*t
                    y = -1.3-t*(length+.54*cos(j+seed))
                    yield 'gilt' if k in (1,12) else colors[(seed+j+side)%6],solid(
                        np.column_stack((x+.39*(_U-.5),y,z)))
        yield from place(face(),0,0,side)


def vault(h,rise):
    """Sixteen folded gores with a common level bearing octagon and lifted rays."""
    def point(i,row):
        a = i*pi/8
        t = row/16
        ray = 1-i%2
        r = 8-(8-.65)*t if row>=0 else 8-row*(.38+.49*ray)
        y = h+rise*t*t+ray*3*t*(1-t) if row>=0 else h+ray*2*t*t*16
        return np.array([r*cos(a),y,r*sin(a)])
    for i in range(16):
        for row in range(-4,16):
            a,b,c,d = (point(i+k,row+l) for l in (0,1) for k in (0,1))
            for j in range(10):
                u = (j+_W[:,None])/10
                v = 1-_U[:,None]
                p = (a+(b-a)*u)*(1-v)+(c+(d-c)*u)*v
                yield 'gilt' if j==(9 if i%2 else 0) else 'kawara',solid(p+_V[:,None]*[0,.16,0])
                if j%2==0:
                    yield 'taruki',solid(p+(_V[:,None]-1)*[0,.2,0])
        a,b = point(i,0),point(i+1,0)
        yield 'ring',rod(a-[0,.4,0],b-[0,.4,0],.2)
        for k in range(16):
            yield "strut",rod(point(i,k)-[0,.4,0],point(i,k+1)-[0,.4,0],.2)
    yield 'crown',rod((0,h+rise-.6,0),(0,h+rise+.4,0),.68)
    yield 'spire',rod((0,h+rise+.4,0),(0,h+rise+5,0),.093)
    for j in range(9):
        y = h+rise+.6+j*.46
        yield 'gilt',rod((0,y,0),(0,y+.16,0),.61-.05*j)


def pavilion(rank):
    h = 15+rank*4
    yield from vault(h,9+rank*3)
    for i in range(16):
        x,z = 8*cos(i*pi/8),8*sin(i*pi/8)
        yield 'ishi',block(x-.6,x+.6,1,1.6,z-.6,z+.6)
        yield 'lacquer',block(x-.34,x+.34,1.6,h-1.24,z-.34,z+.34)
        yield from tokyo(x,h-1.24,z,1 if z>=0 else -1)
        for y in (2,h-3,h-1.5):
            yield 'gilt',block(x-.39,x+.39,y,y+.19,z-.39,z+.39)
    for j in (-1,0,1):
        z = j*5
        for s in (-1,1):
            x = s*6.7
            yield 'ishi',block(x-.48,x+.48,1,1.5,z-.48,z+.48)
            yield 'pillar',block(x-.29,x+.29,1.5,h-2,z-.29,z+.29)
        yield 'nuki',block(-7.1,7.1,h-2,h-1.4,z-.3,z+.3)
        for i in (-1,0,1):
            for role,m in reel(i+2*j+rank,h-9+cos(i+j)):
                yield role,m.apply_translation([i*4.7,h-4,z])


def members():
    yield 'court',block(-91,91,-.3,0,-27,23)
    for j in range(-344,344):
        yield 'board',block(j/4,(j+1)/4,.84,1,-11,11)
    for x in range(-84,85,3):
        yield 'bearer',block(x-.3,x+.3,.45,.84,-11,11)
        for z in range(-10,11,5):
            yield 'ishi',block(x-.43,x+.43,0,.45,z-.43,z+.43)
    for i in range(-3,4):
        yield from place(pavilion(3-abs(i)),24*i,0)
        for j in range(5):
            z = -13+j*.4
            yield 'tread',block(i*24-3,i*24+3,0,.2*(j+1),z,z+.4)
