"""Sumba-inspired uma mbatangu court; conjectural crossed drift joinery, metres Y up."""
from itertools import product
import numpy as np
from .garan import place
from .kigumi import block, solid
from .woolhall import cut_stock


def core():
    """Four continuous posts. Drop X ties first, then Z; drive both keys from negative ends."""
    levels = [7,7.18,7.34,7.5,7.68,7.84,8]
    def taper(mesh):
        x,y,z = mesh.vertices.T
        y[y==7.34] -= .06*z[y==7.34]
        y[y==7.84] -= .06*x[y==7.84]
        return mesh

    grid = [-.5,-.2,.2,.3,.4,.5]
    for x,z in product((-2.5,2.5),repeat=2):
        post = cut_stock(grid,[.25]+levels,grid,lambda i,j,k:
                         j==0 or (i!=1 and k!=1 and not (i==3 and j==2 or k==3 and j==5)))
        for role,m in [('fork',post),('drift',block(.3,.4,7.18,7.34,-.7,.7)),
                       ('tusk',block(-.7,.7,7.68,7.84,.3,.4))]:
            yield role,taper(m).apply_translation([x,0,z])
    along = [-3.6,-2.2,-2.1,2.8,2.9,3.6]
    for p in (-2.5,2.5):
        a = cut_stock(along,levels[:4],[-.2,.2],lambda i,j,k: j!=1 or i not in (1,3))
        b = cut_stock([-.2,.2],levels[3:],along,lambda i,j,k: j!=1 or k not in (1,3))
        yield 'warp',taper(a).apply_translation([0,0,p])
        yield 'weft',taper(b).apply_translation([p,0,0])


def roof(turn,peak):
    # Swept skirt into a steep, narrow ridge. Adjacent faces share hip trajectories.
    rings = [(8,8,4.5),(5,5,5.85),(3,3,8.25),(2.3,1.7,12),(1.9,.2,peak)]
    def point(r,u):
        a,b,y = r
        return (b*u,y,-a) if turn%2 else (a*u,y,-b)
    for n,(a,b) in enumerate(zip(rings,rings[1:])):
        def panel(l,r,base,top,start,end):
            return solid([(x,y+d,z) for u in (l,r) for d in (base,top)
                          for x,y,z in (point(start,u),point(end,u))])
        for i in range(17):
            u = (i-8)/8
            yield 'rib',panel(u-.013,u+.013,-.25,0,a,b)
        for j in range(8):
            start,end = [np.add(a,np.subtract(b,a)*t/8) for t in (j,j+1)]
            for i in range(24):
                yield ('reed','straw','reed','honey','straw')[(i*7+j*3+n)%5],panel(
                    i/12-1,(i+1)/12-1,0,.26+.018*((i+j)%3),start,end)


def house(peak):
    yield from core()
    for x,z in product((-5,-2.5,0,2.5,5),repeat=2):
        yield 'ishi',block(x-.62,x+.62,0,.25,z-.62,z+.62)
        if abs(x)==abs(z)==2.5:
            continue
        h = 5.6 if max(abs(x),abs(z))==5 else 1.5
        yield 'pile',block(x-.15,x+.15,.25,h,z-.15,z+.15)
    for x in np.arange(-5,5.01,1.25):
        spans = [(-6,-3),(-2,2),(3,6)] if abs(x)==2.5 else [(-6,6)]
        for l,r in spans:
            yield 'joist',block(x-.12,x+.12,1.5,1.85,l,r)
    for i in range(60):
        x = i*.2-6
        spans = [(-6,-3),(-2,2),(3,6)] if 2<=abs(x+.1)<3 else [(-6,6)]
        for l,r in spans:
            yield 'board',block(x,x+.198,1.85,2,l,r)
    for turn in range(4):
        yield from place(roof(turn,peak),0,0,turn)
        def face():
            yield 'sill',block(-5.3,5.3,5.32,5.6,-5.16,-4.84)
            for i in range(50):
                x = i*.2-5
                if not turn and abs(x+.1)<1:
                    continue
                yield 'bamboo',block(x,x+.19,2,4.2,-4.9,-4.8)
                yield 'renji',block(x,x+.07,4.2,5.32,-4.9,-4.8)
                for j in range(7):
                    yield ('coal','ochre','ivory','ochre')[(min(i%8,7-i%8)+j)%4],block(
                        x,x+.199,2.5+.15*j,2.65+.15*j,-4.94,-4.9)
        yield from place(face(),0,0,turn)
    yield 'crest',block(-2.4,2.4,peak-.25,peak+.45,-.21,.21)
    for x in (-2.2,2.2):
        yield 'finial',block(x-.1,x+.1,peak,peak+1.4,-.12,.12)
    for i in range(10):
        yield 'tread',block(-1,1,.2*i,.2*i+.2,-9+.3*i,-8.7+.3*i)
    for x in (-.9,.9):
        m = block(x-.08,x+.08,-.25,0,-9,-6)
        m.vertices[:,1] += (m.vertices[:,2]+9)*2/3
        yield 'string',m
    yield 'hearth',block(-1,1,2,2.3,-1,1)


def members():
    for x in (-18,0,18):
        for side in (-1,1):
            yield from place(house(24 if not x else 18),x,side*14,1-side)
        for dx,dz in product((-1,1),repeat=2):
            yield 'ishi',block(x+dx-.28,x+dx+.28,0,1.3,dz-.28,dz+.28)
        yield 'ishi',block(x-2,x+2,1.3,1.8,-1.6,1.6)
