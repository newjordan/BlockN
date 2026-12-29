"""Echizen Nagashi — invented paper procession. Metres, Y up.
Hand motion prescribed: scoop, shake fibres across the mould, drain.
"""
import numpy as np
from .sanmon import members as gate
from .kigumi import block, sori
from .woolhall import cut_stock

SITES = [(x,z) for z in (-15,-21,-27,-33) for x in range(-21,22,7) if x]


def corner(draft=.10):
    """One quarter vat. Split tusk fills a vertical mortise outside the end wall."""
    y = [0,.35,1.05,1.4]
    z = [0,1.2,1.26,1.44,1.5,1.7]
    yield 'end',cut_stock([1.8,2.1],y,z,lambda i,j,k:not (j==1 and k==2))
    yield 'side',cut_stock([0,1.8,2.1,2.34,2.52],y,[1.2,1.26,1.30,1.40,1.44,1.5],
                           lambda i,j,k:i==0 or j==1 and 1<=k<=3 and not (i==k==2))
    for r,a in [('heel',2.1),('toe',2.22)]:
        m = block(a,a+.12,.16,1.24,1.30,1.40)
        x,h,_ = m.vertices.T
        mask = np.isclose(x,2.22)
        x[mask] += draft*(h[mask]-.7)
        yield r,m


def mould():
    yield 'grip',block(-1.44,1.44,.38,.46,-.05,.05)
    for s in (-1,1):
        x = s*1.25
        yield 'handle',block(x-.05,x+.05,.08,.38,-.05,.05)
        yield 'edge',block(x-.05,x+.05,-.08,.08,-.84,.84)
        yield 'rim',block(-1.2,1.2,-.08,.08,s*.79-.05,s*.79+.05)
    for j in range(148):
        a = j*.01-.74
        yield 'reed',block(-1.2,1.2,-.02,0,a,a+.008)
    for j in range(-11,12):
        yield 'thread',block(j*.1-.006,j*.1+.006,-.03,-.02,-.74,.74)


def pose(t,i):
    x,z = SITES[i]
    p = t*np.pi/2
    dip = (1-np.cos(p))/2
    sign = (-1)**i
    return np.column_stack([x+.24*dip*np.sin(6*p),2.18-1.45*dip,z+.17*sign*np.sin(p)]),sign*.33*np.sin(p)


def moving():
    for x,z in SITES:
        for r,m in mould():
            yield r,m.apply_translation([x,2.18,z])


def banners():
    # Backlit paper mosaics; a travelling wave of vermilion suns.
    for s in (-1,1):
        for i in range(15):
            z = -35+3*i
            x = s*(26 if z< -10 else 22)
            h = 7+.48*i
            yield 'foot',block(x-.64,x+.64,0,.56,z-.64,z+.64)
            yield 'mast',block(x-.11,x+.11,.56,h+.42,z-.11,z+.11)
            yield 'spar',block(x-.09,x+.09,h,h+.14,z+.11,z+2.76)
            for j in range(12):
                for k in range(24):
                    a,b = z+.2+.2*j,h-.2*k
                    d = (j-5.5)**2+(k-8)**2
                    role = 'sun' if d<19 else 'indigo' if k>16+2*np.cos(j+i) else 'paper'
                    yield role,block(x-.018,x+.018,b-.2,b,a,a+.2)


def members():
    yield 'earth',block(-29,29,-.72,-.3,-38,12)
    for i in range(232):
        a = i/4-29
        yield 'deck',block(a,a+.25,-.3,0,-38,12)
    yield from gate()
    yield from sori(18.6,11.6,4,1.6,7.9,rows=9)
    yield from banners()
    stock = list(corner())
    for x,z in SITES:
        yield 'sole',block(x-2.1,x+2.1,0,.18,z-1.7,z+1.7)
        yield 'pulp',block(x-1.8,x+1.8,.18,1.29,z-1.2,z+1.2)
        for s in (-1,1):
            for d in (-1,1):
                for r,m in stock:
                    yield r,m.copy().apply_scale([s,1,d]).apply_translation([x,.18,z])
    yield from moving()
