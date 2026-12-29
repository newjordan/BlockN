"""Fukui Kami — imagined festival of paper, counterphased hinoki cams. Y up, m."""
import numpy as np
from .kigumi import block
from .mino import lantern, sleeve
from .woolhall import cut_stock

SITES = [(x,z) for z in (0,8,-8) for x in (0,-10,10)]
HEIGHT = 2.35


def drum():
    # Flush cross pins pass through hub AND shaft, clear of the eccentric rim.
    xs = [-4.6,-2.08,-1.92,1.92,2.08,4.6]
    ys = [-.16,-.06,.06,.16]
    yield 'arbor',cut_stock(xs,ys,[-.16,.16],lambda i,j,k:not(i%2 and j==1))
    for s in (-1,1):
        x = 2*s
        hub = cut_stock([-.42,-.08,.08,.42],[-.32,*ys,.32],[-.32,-.16,.16,.32],
                        lambda i,j,k:not(k==1 and 1<=j<=3 or i==1 and j==2))
        yield 'hub',hub.apply_translation([x,0,0])
        yield 'pin',cut_stock([x-.08,x+.08],[-.06,.06],[-.32,-.16,.16,.32],lambda *p:True)
        rim = sleeve(.84,.32,1,True)
        p = rim.vertices[:,1:]
        p[np.linalg.norm(p,axis=1)>.8,0] += .4*s
        yield 'cam',rim.apply_translation([x,0,0])
        yield 'neck',sleeve(.84,.16,.3,True).apply_translation([4*s,0,0])


def stamp(s):
    x = 2*s
    y = 1+.4*s
    yield 'shoe',block(x-.5,x+.5,y,y+.24,-2.2,.8)
    yield 'ram',block(x-.21,x+.21,y-2.14,y,-2.11,-1.69)
    yield 'mallet',block(x-.54,x+.54,y-2.64,y-2.14,-2.44,-1.36)


def motion():
    for x,z in SITES:
        for group in (drum(),stamp(-1),stamp(1)):
            for r,m in group:
                yield r,m.apply_translation([x,HEIGHT,z])


def mill():
    for s in (-1,1):
        x = 4*s
        yield 'bearing',sleeve(.72,.31,.51,False,True).apply_translation([x,HEIGHT,0])
        yield 'standard',block(x-.36,x+.36,0,HEIGHT-.51,-.51,.51)
        x = 2*s
        yield 'vat',block(x-.92,x+.92,0,.3,-2.82,-.98)
        yield 'pulp',block(x-.75,x+.75,.3,.32,-2.65,-1.15)
        for t in (-1,1):
            a = x+.835*t
            yield 'vat',block(a-.085,a+.085,.3,1.02,-2.82,-.98)
            b = -1.9+.835*t
            yield 'vat',block(x-.75,x+.75,.3,1.02,b-.085,b+.085)
        yield 'guide',sleeve(.38,.22,.44,True,True).apply_transform(
            [[0,-1,0,x],[1,0,0,2.25],[0,0,1,-1.9],[0,0,0,1]])
        yield 'upright',block(x+.44,x+.76,0,2.44,-2.12,-1.68)


def members():
    yield 'stream',block(-53,53,-2,-1,-23,23)
    for dx in (0,-35,35):
        r = 10 if dx else 16
        yield 'ishi',block(dx-r-1,dx+r+1,-1,-.2,-r-1,r+1)
        for j in range(-4*r-4,4*r+4):
            yield 'board',block(dx-r-1,dx+r+1,-.2,0,j/4,(j+1)/4)
        for role,m in lantern(r,0,True):
            yield role,m.apply_translation([dx,0,0])
        if dx:
            yield 'bridge',block(min(dx,0)+ (11 if dx<0 else 17),max(dx,0)-(17 if dx<0 else 11),-.28,0,-3,3)
            for z in range(-8,9,2):
                for x in range(-8,9,4):
                    yield 'rack',block(dx+x-.08,dx+x+.08,0,4.3,z-.08,z+.08)
                for h in (2,4):
                    yield 'rail',block(dx-8,dx+8,h,h+.12,z-.2,z-.08)
                    for j in range(16):
                        yield 'washi',block(dx-7.93+j,dx-7.07+j,h-1.56,h+.12,z-.23,z-.2)
    for x,z in SITES:
        for role,m in mill():
            yield role,m.apply_translation([x,0,z])
    yield from motion()
