"""Yamagata Hana — imagined Hanagasa dance bowl. Metres, Y up."""
from math import cos, sin, tau
import numpy as np
from .mino import sleeve
from .bonsho import rod
from .woolhall import block, cut_stock

N = 24
STEP = tau/N


def crown(t=.12):
    """Shouldered hinoki king post; sloping wedge driven along X above the table."""
    post = cut_stock([-1,-.65,.65,1],[0,11,12,12.45,13],[-1,-.65,-.26,.26,.65,1],
                     lambda i,j,k: not j or i==1 and 0<k<4 and (j,k)!=(2,2))
    grid = [-1.9,-1,-.65,0,.65,1,1.9]
    table = cut_stock(grid,[11,12],grid,lambda i,j,k: not (2<=i<=3 and 2<=k<=3))
    # Map six intervals per side onto a regular 24-gon, retaining the square socket.
    for v in table.vertices:
        x,y,z = v
        if abs(x)==1.9:
            a = (grid.index(z)-3)*STEP
            v[[0,2]] = x*cos(a),1.9*sin(a)
        elif abs(z)==1.9:
            a = (grid.index(x)-3)*STEP
            v[[0,2]] = 1.9*sin(a),z*cos(a)
    key = block(-1.45,1.45,12,12.45,-.26,.26)
    for m in (post,key):
        x,y,z = m.vertices.T
        y[y==12.45] += x[y==12.45]*t
    yield 'king',post
    yield 'table',table
    yield 'kusabi',key


def spin(parts,a):
    for role,m in parts:
        x,y,z = m.vertices.T
        x[:],z[:] = x*cos(a)-z*sin(a),x*sin(a)+z*cos(a)
        yield role,m


def sector(r,R,h,H,d,w=STEP/2):
    m = block(r,R,0,d,-w,w)
    x,y,z = m.vertices.T
    y += h+(x-r)*(H-h)/(R-r)
    x[:],z[:] = x*np.cos(z),x*np.sin(z)
    return m


def bearing(z,width):
    m = sleeve(width,.082,.15,False,True)
    m.vertices[:] = m.vertices[:,[1,2,0]]+[3,12,z]
    return m


def petal():
    # Width grows more slowly than available arc even at full elevation.
    yield 'eye',bearing(0,.2)
    yield 'rib',block(3.15,3.2,11.85,12.15,-.1,.1)
    for j in range(36):
        beam = block(3.2+j*.4,3.6+j*.4,11.85,12.15,-.1,.1)
        beam.vertices[:,1] += .9*((beam.vertices[:,0]-3.2)/14.4)**8
        yield 'rib',beam
        for s in (-1,1):
            m = block(j,j+1,12.15,12.26,*sorted([0,s]))
            x,y,z = m.vertices.T
            u = x.copy()/36
            x[:] = 3.2+14.4*u
            z *= .19+.73*np.sin(u*2.64)**2+.38*u
            y += .54*z*z/3+.9*u**8
            yield ('gold' if j in (0,17,35) else 'pink' if j%6==1 else 'safflower'),m
    for j in range(16):
        x = 4+j*.8
        yield 'pollen',block(x,x+.19,12.26+.9*((x-3.2)/14.4)**8,
                            12.47+.9*((x-3.2)/14.4)**8,-.1,.1)


def dance():
    for i in range(N):
        yield from spin(petal(),STEP*i+STEP/2)


def bay(i):
    yield 'arm',sector(1.9,3.2,11.2,11.2,.58)
    yield 'pivot',rod([3,12,-.31],[3,12,.31],.08)
    for z in (-.2,.2):
        yield 'jaw',bearing(z,.16)
        yield 'leg',block(2.85,3.15,11.78,11.85,z-.08,z+.08)
    yield 'board',sector(1,20,-.3,-.3,.3)
    for j in range(12):
        h = .48*j
        r = 20+j
        yield 'riser',sector(r,r+1,-.3,-.3,h+.25)
        for k in range(4):
            yield 'board',sector(r+k/4,r+(k+1)/4,h-.05,h-.05,.1)
        if i%4:
            yield 'seat',sector(r+.52,r+.96,h+.05,h+.42,.12)
        else:
            yield 'tread',sector(r+.5,r+1,h+.05,h+.05,.24)
    for r in (21,31):
        h = (r-20)*.48
        yield 'ishi',block(r-.65,r+.65,h-.5,h+.46,-.65,.65)
        yield 'red',block(r-.41,r+.41,h+.46,12,-.41,.41)
        for j in range(6):
            a = .56+j*.32
            yield 'gold' if j%2 else 'nuki',block(r-a,r+a,12+j*.25,12.25+j*.25,-.54,.54)
        yield 'keta',sector(r-.38,r+.38,13.5,13.5,.6)
    yield 'rail',sector(18.8,19.3,14.45,14.45,.2)
    yield 'tie',block(18,34,14.1,14.65,-.32,.32)
    yield 'red',block(25.65,26.35,14.65,18.6,-.32,.32)
    yield 'ridge',sector(25.6,26.4,18.6,19,.6)
    def roof(r):
        return 15+4*(1-abs(r-26)/8)**2
    for j in range(12):
        a = STEP*((j+.5)/12-.5)
        for k in range(40):
            r = 18+.4*k
            yield from spin([('kawara',sector(r,r+.4,roof(r),roof(r+.4),.14,STEP/24))],a)
        for k in range(8):
            r = 18+2*k
            yield from spin([('taruki',sector(r,r+2,roof(r)-.35,roof(r+2)-.35,.35,.003))],a)
        if j%2:
            yield from spin([('amber',block(18.85,19.25,12,12.86,-.22,.22)),
                             ('ink',block(19,19.1,12.86,14.65,-.04,.04))],a)


def members():
    yield from crown()
    for i in range(N):
        yield from spin(bay(i),STEP*i+STEP/2)
    yield from dance()
