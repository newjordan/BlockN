"""Awen — speculative Welsh festival rotunda. Metres, Y up, radial X."""
from math import pi, tan, sin
import numpy as np
import trimesh
from .woolhall import block, cut_stock, brace


N = 32
HALF = tan(pi/N)


def harp(rake=.18):
    """Harp pillar through hammerhead. Two square pins climb in opposite directions."""
    if not 0 <= rake <= .3:
        raise ValueError('pin breakout')
    xs = [23.7,24.6,24.89,25.11,25.4,31.5]
    ys = [12,12.26,12.46,12.94,13.14,13.4]
    zs = [-.6,-.26,.26,.6]
    def bore(m):
        _,y,z = m.vertices.T
        y[:] += rake*z*(np.isin(y,[12.26,12.46]).astype(float)-np.isin(y,[12.94,13.14]))
        return m
    yield 'hammer',bore(cut_stock(xs,ys,zs,lambda i,j,k:
        not (k==1 and 1<=i<=3 or i==2 and j in (1,3))))
    yield 'pillar',bore(cut_stock(xs[1:-1],[11.4,*ys,17.5],zs[1:3],
                                  lambda i,j,k: i!=1 or j not in (2,4)))
    for j in (1,3):
        yield 'pin',bore(cut_stock(xs[2:4],ys[j:j+2],[-.93,*zs,.93],lambda *p: True))


def sector(a,b,h,d,u=-1,v=1):
    """One annular stave; u,v are fractions of a half bay."""
    m = block(a,b,0,d,u,v)
    x,y,z = m.vertices.T
    z[:] *= HALF*x
    y[:] += h(x) if callable(h) else h
    return m


def roofline(x):
    return 14+.55*(32-x)


def neck(x):
    return 17.45-.5*(x-25)-.63*sin((x-25)*pi/3)


def spoke():
    yield from harp()
    yield 'foot',block(31,33,0,1,-1,1)
    yield 'mast',block(31.5,32.5,1,14,-.5,.5)
    yield 'knee',brace(32,7,0,-7,5)
    yield 'arch',brace(25,13.4,0,-11,10.5)
    for i in range(24):
        x = 25+i*.25
        m = block(x,x+.25,0,.33,-.24,.24)
        for p in m.vertices:
            p[1] += neck(p[0])
        yield 'neck',m
        if 1<i<24:
            yield 'string',block(x-.035,x+.035,13.4,neck(x)+.07,-.05,.05)
    for role,a,b,h,d in [('rafter',5,34,roofline,.64),('spire',.26,6,lambda x:40-1.6*x,.35)]:
        m = block(a,b,0,d,-.16,.16)
        m.vertices[:,1] += h(m.vertices[:,0])
        yield role,m
    yield 'lantern',block(4.8,5.2,29,32,-.18,.18)
    for y in (29,31.4):
        yield 'ring',sector(4.6,5.4,y,.6)
    for i in range(12):
        yield 'light',sector(4.96,5.04,29.6,1.8,-1+i/6,-.85+i/6)
    for i in range(58):
        a = 5+i*.5
        yield 'roof',sector(a,a+.5,lambda x:roofline(x)+.64,.17)
        yield 'gold' if i%8==0 else 'seam',sector(a,a+.5,lambda x:roofline(x)+.81,.12,-.04,.04)
    yield 'green',sector(.26,6,lambda x:40.35-1.6*x,.15)
    yield 'eave',sector(33.6,34,12.7,.85)
    # Open arcade and lower skirt
    for y in (11.4,):
        yield 'rail',sector(31.75,32.25,y,.55)
    for s in (-1,1):
        m = brace(0,7,32,s*3.15,4.4)
        yield 'wind',m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
    for i in range(24):
        x = 31+i*.5
        yield 'skirt',sector(x,x+.5,lambda r:10-.42*(r-31),.25)
    yield 'outer',block(41.7,42.3,0,5.4,-.3,.3)
    yield 'rail',sector(41.7,42.3,4.9,.5)
    for i in range(20):
        yield 'deck',sector(31+i*.6,31.6+i*.6,0,.3)


def members():
    yield 'finial',block(-.26,.26,39,43,-.26,.26)
    yield 'dais',block(-.5,.5,0,1.5,-.5,.5)
    parts = list(spoke())
    for k in range(N):
        rot = trimesh.transformations.rotation_matrix(2*pi*k/N,[0,1,0])
        for role,m in parts:
            yield role,m.copy().apply_transform(rot)
        if k%4==0:
            for step in range(36):
                a = 31+step/3
                yield "approach",sector(a,a+1/3,.3,5.88-step*.16,.36,.96).apply_transform(rot)
        for j in range(30):
            yield 'stage',sector(.5+.25*j,.75+.25*j,0,1.5).apply_transform(rot)
        for j in range(22):
            a = 9+j
            aisle = k%4==0
            h = .28*j
            yield 'tier',sector(a,a+1,0,h+.25).apply_transform(rot)
            if aisle:
                yield 'step',sector(a+.5,a+1,h+.25,.14).apply_transform(rot)
            else:
                for u in (-.8,.6):
                    yield 'leg',sector(a+.3,a+.7,h+.25,.41,u,u+.2).apply_transform(rot)
                yield 'seat',sector(a+.23,a+.77,h+.66,.12,-.96,.96).apply_transform(rot)
                yield 'back',sector(a+.73,a+.82,h+.78,.48,-.96,.96).apply_transform(rot)
