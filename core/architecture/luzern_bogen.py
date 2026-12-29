"""Reuss festival crossing: five polygonal arch spans, metres, Y up."""
import numpy as np
from .garan import place
from .kigumi import block
from .lucerne import gable, railing, tower
from .woolhall import cut_stock, brace


NODES = np.arange(-20,21,4)
HEIGHTS = -.3-12*(NODES/20)**2
STEPS = (-.3,.3,-.3,0,.3,-.3,.3)


def bend(m):
    x,y,z = m.vertices.T
    y += np.interp(x,[-20,-19.5,*NODES[1:-1],19.5,20],
                   [HEIGHTS[0],*HEIGHTS,HEIGHTS[-1]])
    return m


def rib():
    """Alternating compression teeth; square drift straddles each centre seam."""
    for i,a in enumerate(NODES[:-1]):
        b = a+4
        xs = [a,a+.5] if i==0 else [a+d for d in (-.3,-.12,0,.12,.3)]
        xs += [b-.5,b] if b==20 else [b+d for d in (-.3,-.12,0,.12,.3)]
        def keep(k,j,_):
            mid = (xs[k]+xs[k+1])/2
            l = 0 if a==-20 else (.12 if j==3 else STEPS[j])
            r = 0 if b==20 else (-.12 if j==3 else STEPS[j])
            return a+l<mid<b+r
        yield ('larch' if i%2 else 'oak'),bend(cut_stock(
            xs,[-.8,-.57,-.34,-.12,.12,.34,.57,.8],[-.38,.38],keep))
        if b!=20:
            yield 'drift',bend(cut_stock([b-.12,b,b+.12],[-.12,.12],[-.56,.56],lambda *p: True))


def span():
    for z in range(-4,5,2):
        yield from place(rib(),0,z)
        for x,h in zip(NODES,HEIGHTS):
            if x and x!=20:
                m = block(x-.25,x+.25,.8,1,z-.25,z+.25)
                if x!=-20:
                    # Split bottom edge at polygon vertex for full bearing.
                    m = cut_stock([x-.25,x,x+.25],[.8,1],[z-.25,z+.25],lambda *p: True)
                top = m.vertices[:,1]==1
                bend(m)
                m.vertices[top,1] = .5
                yield 'spandrel',m
        yield 'stringer',block(-20,20,.5,1.1,z-.32,z+.32)
    for i in range(80):
        x = -20+i*.5
        yield 'joist',block(x+.1,x+.4,1.1,1.44,-5,5)
    for i in range(40):
        yield 'deck',block(-20,20,1.44,1.6,i/4-5,(i+1)/4-5)


def members():
    for x in range(-80,81,40):
        yield from place(span(),x,0)
    for x in range(-100,101,40):
        yield 'capbeam',block(x-1,x+1,-14,-13.1,-5,5)
        for z in range(-4,5,2):
            yield 'pile',block(x-.42,x+.42,-21,-14,z-.42,z+.42)
            if x==100:
                yield "spandrel",block(x-.25,x+.25,-11.5,.5,z-.25,z+.25)
            for s in (-1,1):
                if abs(x+4*s)<100:
                    yield "brace",brace(x+s*.25,-8,z,3.5*s,8.5)
    ports = {-60:1,-20:-1,20:1,60:-1}
    for x,s in ports.items():
        for role,m in place(tower(),x,13*s,0 if s>0 else 2):
            if role=='pile':
                m.vertices[m.vertices[:,1]<-9,1] = -21
            yield role,m
        yield 'landing',block(x-2,x+2,1.15,1.6,*sorted([s*5,s*7]))
    for i in range(51):
        x = 4*i-100
        yield from place(gable(i),x,0)
        if i==50:
            break
        for s in (-1,1):
            if s not in (ports.get(x),ports.get(x+4)):
                yield from railing(x,4*s)
            for j in range(18):
                for k in range(12):
                    a = x+k/3
                    m = block(a,a+.332,11.1,11.23,*sorted([s*j*.3,s*(j+1)*.3]))
                    m.vertices[:,1] -= abs(m.vertices[:,2])
                    yield 'kawara',m
