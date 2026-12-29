"""Sibiu Breasla — imagined Saxon carpenters' hill guild. Y up, metres."""
from math import tau, sqrt
import numpy as np
from .garan import place
from .woolhall import block, cut_stock
from .paro_thongdrel import roof


def dragon(p=.055):
    """Oak diagonal over a transverse trimmer, two offset square trenails."""
    xs = [-.4,-.17-p,-.17+p,.17-p,.17+p,.4]
    zs = [-1.75,-1.54-p,-1.54+p,-1.26-p,-1.26+p,-1.05]
    yield 'dragon',cut_stock(xs,[0,.32,.64],[-4,*zs,1.05],
        lambda i,j,k: k in (0,6) or j==1 and (i,k) not in ((1,2),(3,4)))
    yield 'trimmer',cut_stock([-2.4,*xs,2.4],[0,.32,.64],zs,
        lambda i,j,k: i in (0,6) or j==0 and (i,k) not in ((2,1),(4,3)))
    for x,z in ((-.17,-1.54),(.17,-1.26)):
        yield 'pin',block(x-p,x+p,-.1,.64,z-p,z+p)


def wall(r,y):
    yield 'post',block(r-.3,r+.3,y,y+4.04,r-.3,r+.3)
    yield 'sill',block(-r+.3,r-.3,y+3.68,y+4.04,r-.22,r+.22)
    w = (2*r-.6)/7
    for i in range(7):
        a = -r+.3+i*w
        b = a+w-.2
        if i<6:
            yield 'post',block(b,b+.2,y,y+3.68,r-.18,r+.18)
        if i==3:
            yield 'plaster',block(a,b,y+3,y+3.68,r-.1,r+.1)
            continue
        for lo,hi in ((0,1.35),(3,3.68)):
            yield 'plaster',block(a,b,y+lo,y+hi,r-.1,r+.1)
            for s in (0,1):
                m = block(a,a+.14,y+lo,y+hi,r+.1+s*.05,r+.15+s*.05)
                m.vertices[:,0] += (b-a-.14)*(s+(1-2*s)*(m.vertices[:,1]-y-lo)/(hi-lo))
                yield 'brace',m
        for h in (1.35,2.12,2.88):
            yield 'red',block(a,b,y+h,y+h+.12,r-.18,r+.18)
        for k in range(6):
            x = a+k*(b-a)/6
            yield 'mullion',block(x,x+.08,y+1.47,y+2.88,r-.08,r+.08)


def tower(n):
    for j in range(n):
        r,y = 8+j*.5,j*4.8
        for side in range(4):
            yield from place(wall(r,y),0,0,side)
            for role,m in dragon():
                x,_,z = m.vertices.copy().T
                m.vertices[:,0] = r+(x+z)/sqrt(2)
                m.vertices[:,2] = r+(z-x)/sqrt(2)
                m.vertices[:,1] += y+4.04
                yield from place([(role,m)],0,0,side)
        for k in range(-int(r)+3,int(r)-2):
            yield 'joist',block(k-.12,k+.12,y+4.04,y+4.68,-r-.5,r+.5)
        for k in range(int(4*r+2)):
            z = -r-.5+k*.5
            yield 'board',block(-r-.5,r+.5,y+4.68,y+4.8,z,z+.498)
        for x in (-4,4):
            for z in (-4,4):
                yield 'king',block(x-.24,x+.24,y,y+4.04,z-.24,z+.24)
            yield 'tie',block(x-.24,x+.24,y+3.58,y+4.04,-r+.3,r-.3)
    h = n*4.8
    radius = 10+n//2
    yield 'mast',block(-.2,.2,h,h+1.378*(radius-.5),-.2,.2)
    for side in range(4):
        for x in range(1-radius,radius):
            # Shorten jack rafters against the hip at each successive station.
            m = block(x-.09,x+.09,-.32,0,max(.5,abs(x)+.1),radius)
            m.vertices[:,1] += h+1.378*(radius-m.vertices[:,2])
            yield from place([('rafter',m)],0,0,side)
        m = block(-.1,.1,-.4,0,.5,radius)
        m.vertices[:,0] += m.vertices[:,2]
        m.vertices[:,1] += h+1.378*(radius-m.vertices[:,2])
        yield from place([('hip',m)],0,0,side)
    for role,m in roof(h,radius,radius):
        m.vertices[:,1] = h+2.6*(m.vertices[:,1]-h)
        yield role,m


def sector(a,b,r,R,y,h):
    m = block(0,1,y,y+h,r,R)
    u,_,d = m.vertices.copy().T
    t = a+(b-a)*u
    m.vertices[:,0] = d*np.sin(t)
    m.vertices[:,2] = d*np.cos(t)
    return m


def spiral(n):
    step = tau/24
    h = 4.8*n
    for k in range(24):
        a,b = (k-.5)*step,(k+.5)*step
        yield 'spindle',sector(a,b,.08,.55,0,h)
        yield 'shaft',sector(a,b,2.85,3.15,h,1)
        for j in range(n):
            y = j*4.8
            yield 'tread',sector(a,b,.55,2.85,y+.2*k,.2)
            if k not in (0,1,23):
                yield 'shaft',sector(a,a+.05,2.85,3.15,y,4.8)
                for i in range(6):
                    yield 'louvre',sector(a+.05,b,2.92,3.04,y+.8*i,.41)
        if k<12:
            yield 'deck',sector(a,b,.55,2.85,h,.12)
        for j in range(18):
            r = 3.8-.2*j
            m = sector(a,b,r-.2,r,h+1+.58*j,.16)
            x,_,z = m.vertices.T
            m.vertices[:,1] += 2.9*(r-(x*x+z*z)**.5)
            yield 'rim' if j%4==0 else 'slate',m
    yield 'finial',block(-.16,.16,h+11,h+13,-.16,.16)
    for j in range(n):
        y = j*4.8
        end = 7-j*.5
        for k in range(12):
            z = 2.8+(end-2.8)*k/12
            yield 'bridge',block(-.93,.93,y-.16,y,z,z+(end-2.8)/12)
        for x in (-.9,.9):
            yield 'string',block(x-.1,x+.1,y-.41,y-.16,2.6,end)
            yield 'red',block(x-.07,x+.07,y+1,y+1.14,3.15,end)
            for i in range(6):
                z = 3.15+(end-3.25)*i/5
                yield 'baluster',block(x-.05,x+.05,y,y+1,z,z+.1)


def members():
    for i in range(14):
        yield 'hill',block(-55+i,55-i,-7+.5*i,-6.5+.5*i,-34+i,38-i)
    for x,z,n in ((-30,0,4),(0,11,6),(30,0,4)):
        yield from place(tower(n),x,z)
        yield from place(spiral(n),x,z-15)
