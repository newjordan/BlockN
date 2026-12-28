"""Kaidan-in: octagonal ordination hall between two mountain kondō. Y up."""
from math import pi
import numpy as np
from trimesh.transformations import rotation_matrix
from . import garan, kondo
from .kigumi import block, mitesaki, wedged_bent
from .uto import bored
from .yumedono import drum, sector, SPLAY


def splice(r, h):
    """Laminated ring: opposed half-depth leaves with a tapered vertical bore."""
    for s in (-1,1):
        low = min(0,s*.36)
        a,b = sorted((s*r*SPLAY,-s*.8))
        leaf = bored(a,b,-.32,.32,low,low+.36,0)
        leaf.apply_transform(rotation_matrix(-pi/2,[1,0,0]))
        v = leaf.vertices
        throat = abs(v[:,0])<.1
        v[throat,0] *= 3+v[throat,1]
        a,b = sorted((s*r*SPLAY,s*.8))
        back = block(a,b,-low-.36,-low,-.32,.32)
        for role,m in [('underlap' if s<0 else 'overlap',leaf),('backing',back)]:
            v = m.vertices
            end = v[:,0]*s>1
            v[end,0] = s*(r-v[end,2])*SPLAY
            yield role,m.apply_translation([0,h,-r])
    pin = block(-.04,.04,-.56,.58,-.04,.04)
    pin.vertices[:,0] *= 3+pin.vertices[:,1]
    yield 'drawkey',pin.apply_translation([0,h,-r])


def fan(inner,outer,seat,rise,rows,n,cover):
    for j in range(rows):
        a,b = np.linspace(inner,outer,rows+1)[j:j+2]
        for i in range(n):
            for role,inset,y in [('fanrib',.32,0),(cover,0,.2)]:
                m = sector(a,b,y,y+(.2 if not y else .12),
                           -1+2*(i+inset)/n,-1+2*(i+1-inset)/n)
                t = (outer+m.vertices[:,2])/(outer-inner)
                m.vertices[:,1] += seat+rise*(t if cover=='lacquer' else t*t)
                yield role,m


def bay():
    for r,h,span in [(15,9,4.5),(9,16,2.35)]:
        yield from wedged_bent(span,-r,0,h-2.16)
        for x in (-span,span):
            yield from mitesaki(x,h-2.16,-r,-1)
        yield from splice(r,h)
        yield 'outplate',sector(r+1.6,r+2,h-.36,h+.36)
    # Radial hammer beams over the inner ring carry the rising crown.
    for s in (-1,1):
        a,b = sorted((s*.54,s*.72))
        yield 'hammer',sector(.8,9.32,16.36,16.86,a,b)
        for r in (1,4,7):
            top = 16.86+9*((13-r)/12)**2
            yield 'prop',sector(r-.14,r+.14,16.86,top-.36,a,b)
            yield 'hanger',sector(r-.06,r+.06,10.6+4*(7-r)/6+.32,16.36,a,b)
    for r in (1,4,7):
        top = 16.86+9*((13-r)/12)**2
        yield 'purlin',sector(r-.19,r+.19,top-.36,top)
        y = 10.6+4*(7-r)/6
        yield 'cantring',sector(r-.16,r+.16,y-.4,y)
    # Shaped packers carry the concave eaves above level bearing plates.
    for r,lo,outer,run,rise in [(15,9.36,19,9.5,3.8),(16.8,9.36,19,9.5,3.8),
                                (10.8,16.36,13,12,9),(9.5,9.36,19,9.5,3.8)]:
        seat = 9.36 if outer==19 else 16.86
        yield 'packer',sector(r-.12,r+.12,lo,seat+rise*((outer-r)/run)**2)
    yield 'curb',sector(9.32,9.62,9,9.36)
    yield from fan(1,7,10.6,4,6,12,'lacquer')
    for i in range(13):
        u = (i-6)/6.5
        yield 'fringe',sector(6.94,7.06,9.2+.13*(i%3),10.2,u-.026,u+.026)
    yield from fan(1,13,16.86,9,12,26,'kawara')
    yield from fan(9.5,19,9.36,3.8,10,36,'kawara')
    for r in (13.5,19.5):
        yield 'fascia',sector(r-.55,r-.5,16.54 if r<15 else 9.04,17.18 if r<15 else 9.68)


def members():
    for j in range(8):
        yield 'ishi',block(-60+j,60-j,-8+j,-7+j,-34+j,35-j)
        rot = rotation_matrix(j*pi/4,[0,1,0])
        for role,m in bay():
            yield role,m.apply_transform(rot)
        for i in range(4):
            yield 'approach',block(-1.3,1.3,0,.16*(i+1),-8.2+.3*i,-7.9+.3*i).apply_transform(rot)
    for j,r in enumerate((7,5.5,4)):
        for k in range(4):
            y = .64*j+.16*k
            yield ('gilt' if k==3 else 'dais'),drum(r+.1*(k==3),y,y+.16)
    yield 'throne',drum(1.6,1.92,3)
    yield 'boss',drum(1,14.2,14.92)
    yield 'spire',drum(1,25.86,26.5)
    yield 'mast',drum(.19,26.5,33)
    for i in range(9):
        yield 'gilt',drum(1.35-.11*i,27+i*.58,27.2+i*.58)
    for side in (-1,1):
        yield from garan.place(kondo.members(),37*side,1,3 if side>0 else 1)
        yield from garan.place(garan.gallery(-24,24),28*side,23)
    yield from garan.place(garan.gallery(-4,4),0,23)
