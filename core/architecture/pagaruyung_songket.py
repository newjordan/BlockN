"""Songket court: imagined Minangkabau loom hall. X ridge, Y up, metres."""
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place, slope
from .istano import panel, house
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def lock():
    """Shouldered ridge tongue between two horns; opposing meranti draw keys."""
    xs = [-.5,-.36,-.12,.12,.36,.5]
    ys = [-.4,0,.34,.57,1.2]
    def shape(m):
        x,y,z = m.vertices.T
        mask = y==.57
        y[mask] += np.sign(x[mask])*z[mask]*.1
        return m
    yield 'fork',shape(cut_stock(xs,ys[1:],[-.95,-.27,.27,.95],
                                lambda i,j,k:k!=1 and not (j==1 and i in (1,3))))
    yield 'tongue',shape(cut_stock(xs,ys+[3.2],[-.55,-.27,.27,.55],
                                  lambda i,j,k:j==4 or (k==1 and not (j==2 and i in (1,3)))))
    for x in (-.24,.24):
        yield 'kusabi',shape(block(x-.12,x+.12,.34,.57,-.95,.95))


def height(x,z):
    u = abs((x+8)%16-8)
    peak = (np.minimum(1,(8-u)/7.5))**3
    return 15+(12+16*peak)*(1-abs(z)/14)**1.8


def frame(x):
    # Take the lower of both ridge edges and flatten the bearing across the post.
    seat = min(height(x+d,0) for d in (-.5,0,.5))-3.52
    for role,m in lock():
        yield role,m.apply_translation([x,seat,0])
    for s in (-1,1):
        def point(i,w):
            t = i/16
            return (s*(.95+9.05*t+w*t),6+(seat-6+w*1.2)*(1-t)**2.2)
        outline = [point(i,0) for i in range(17)]+[point(i,1) for i in reversed(range(17))]
        m = extrude_profile(outline,1)
        m.vertices[:] = m.vertices @ [[0,0,1],[0,1,0],[-1,0,0]]+[x,0,0]
        yield 'cruck',m
        yield 'pillar',block(x-.27,x+.27,6,14.6,s*12-.27,s*12+.27)
        yield "tie",block(x-.25,x+.25,14.6,15,s*12-2,s*12+2)
    for z in (-12,-10.5,-6,0,6,10.5,12):
        yield 'ishi',block(x-.7,x+.7,0,.5,z-.7,z+.7)
        yield 'stilt',block(x-.45,x+.45,.5,5,z-.45,z+.45)
        for j in range(6):
            y = 1+.6*j
            yield 'gilt' if j%3 else 'lacquer',block(x-.5,x+.5,y,y+.13,z-.5,z+.5)
    yield 'bearer',block(x-.5,x+.5,5,5.5,-12.5,12.5)


def canopy():
    for i in range(-256,256):
        a,b = i/4,(i+1)/4
        for j in range(-28,28):
            yield slope(('ijuk','coal','fibre','coal')[i%4],a,b,j/2,(j+1)/2,height,.18)
            if i%4==0:
                yield slope('rib',a,b,j/2,(j+1)/2,lambda x,z:height(x,z)-.2,.2)
        yield slope('gilt',a,b,-.22,.22,lambda x,z:height(x,0)+.18,.23)
        station = 4*round((a+b)/8)
        if abs(station)<=60 and abs((a+b)/2-station)<.5:
            low = min(height(station+d,0) for d in (-.5,0,.5))-.32
            m = block(a,b,0,1,-.18,.18)
            m.vertices[:,1] = low+_V*(height(m.vertices[:,0],0)-low)
            yield 'spine',m
        else:
            yield slope('spine',a,b,-.18,.18,lambda x,z:height(x,0)-.32,.32)
    for x in range(-64,65,16):
        r = .22-.2*_V
        yield 'tip',solid(np.column_stack((x+r*(2*_U-1),43.41+3*_V,r*(2*_W-1))))
    for x in (-60,60):
        for j in range(-24,24):
            z = (j+_W)/2
            yield 'fan',solid(np.column_stack((x+.2*_U,15+(height(x,z)-15)*_V,z)))


def loom():
    for x in (-1.5,1.5):
        yield 'upright',block(x-.1,x+.1,6,11,-.18,.18)
    for y in (6.85,10.15):
        yield 'roller',block(-1.8,1.8,y-.15,y+.15,-.14,.14)
    # Fold each warp around alternating picks; the gold floats trace lozenges.
    for i in range(24):
        x = (i-11.5)*.11
        for j in range(30):
            y = 7+j*.1
            m = block(x-.05,x+.05,y,y+.1,-.012,.012)
            m.vertices[:,2] += (-1)**(i+j)*.056*(1-2*_V)
            d = abs(i%8-3.5)+abs(j%10-4.5)
            yield ('gilt' if d in (3,4) else 'indigo' if d<3 else 'silk'),m
    for j in range(1,30):
        y = 7+j*.1
        yield 'pick',block(-1.4,1.4,y-.02,y+.02,-.015,.015)


def members():
    yield 'court',block(-69,69,-.4,0,-36,19)
    yield from canopy()
    for x in range(-60,61,4):
        yield from frame(x)
    for z in np.arange(-12,12.51,.5):
        yield 'joist',block(-60.5,60.5,5.5,5.85,z-.12,z+.12)
    for j in range(-242,242):
        yield 'board',block(j/4,(j+1)/4,5.85,6,-12.5,12.5)
    for s in (-1,1):
        for x in range(-58,60,4):
            if s>0 or abs(x)>2:
                yield from panel(x,s*12,6,14.6,s)
        for z in range(-10,12,4):
            yield from place(panel(z,0,6,14.6,-s),60*s,0,1)
        for x in range(-56,57,8):
            yield from place(loom(),x+2,s*4)
        for x in (33,51):
            yield from place(house(True),x*s,-26)
    for j in range(30):
        z = -24.5+j*.4
        yield 'tread',block(-3.5,3.5,0,(j+1)*.2,z,z+.4)
