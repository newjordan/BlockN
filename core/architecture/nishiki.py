"""Nishiki: speculative roofed festival crossing on five Kintai arch bundles.
The roof follows the walk; paired drop tenons lock each bent below its saddle.
"""
import numpy as np
from . import iwakuni, kintai
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def saddle():
    xs = [-.21,-.1,0,.1,.21]
    zs = [-3.38,-3.1,-2.9,2.9,3.1,3.38]
    yield 'saddle',cut_stock(xs,[-.62,-.32],zs,
                             lambda i,j,k: not (i in (1,2) and k in (1,3)))
    for z in (-3,3):
        def taper(m):
            x,y,_ = m.vertices.T
            y[np.isclose(y,-.74)] += .14*x[np.isclose(y,-.74)]
            return m.apply_translation((0,0,z))
        ys = [-.92,-.74,-.62,-.32,3.0]
        depth = [-.2,-.1,-.06,.06,.1,.2]
        yield 'drop',taper(cut_stock(xs,ys,depth,lambda i,j,k: j==3 or
                           (i in (1,2) and 1<=k<=3 and not (j==1 and k==2))))
        yield 'lock',taper(cut_stock([-.36,*xs[1:-1],.36],ys[1:3],depth[2:4],lambda *_: True))


def canopy():
    grid = np.arange(-18,19,1.5)
    for x in grid[1::2]:
        yield from place(saddle(),x,0)
        yield 'tie',block(x-.2,x+.2,3.6,3.92,-4,4)
        for z in np.arange(-3,4,1.5):
            yield 'strut',block(x-.13,x+.13,3.92,5.8-.48*abs(z),z-.13,z+.13)
            yield 'masu',block(x-.2,x+.2,5.8-.48*abs(z),6-.48*abs(z),z-.2,z+.2)
        for z in (-3,3):
            for i in range(3):
                w = .24+.14*i
                yield 'bracket',block(x-w,x+w,3+.2*i,3.2+.2*i,z-.2,z+.2)
    for a in grid[:-1]:
        for z in np.arange(-3,4,1.5):
            h = 6-.48*abs(z)
            m = cut_stock([a,a+1.5],[h,h+.33],[z-.13,z,z+.13],lambda *_: True)
            top = m.vertices[:,1] > h
            m.vertices[top,1] = 6.33-.48*abs(m.vertices[top,2])
            yield "purlin",m
        yield 'ridge',block(a,a+1.5,6.63,6.92,-.19,.19)
        for s in (-1,1):
            def pitched(x,width,h,t,u,v):
                m = block(x,x+width,h,h+t,*sorted((s*u,s*v)))
                m.vertices[:,1] -= .48*abs(m.vertices[:,2])
                return m
            for j in range(3):
                yield 'rafter',pitched(a+.18+.5*j,.14,6.33,.21,0,4.5)
            for i in range(5):
                x = a+.3*i
                for j in range(10):
                    yield 'kawara',pitched(x,.3,6.54,.09,.45*j,.45*(j+1))
                yield 'roll',pitched(x+.11,.08,6.63,.07,.2,4.5)


def members():
    for role,m in kintai.members():
        if role in ('leaf','lamina'):
            continue
        if role=='transom' and np.isclose(abs(m.bounds.mean(0)[0])%3,1.5):
            continue
        yield role,m
    grid = np.arange(-18,19,1.5)
    for center in range(-72,73,36):
        rise = 1.5 if abs(center)==72 else 4.6
        yield from place(iwakuni.bundle(rise),center,0)
        levels = rise*np.maximum(0,1-(grid/16.5)**2)
        for role,m in canopy():
            x,y,_ = m.vertices.T
            y += np.interp(x,grid,levels)
            x += center
            yield role,m
