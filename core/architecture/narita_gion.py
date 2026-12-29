"""Narita Gion mountain approach. Interpretive hinoki steering trucks, Y up."""
import numpy as np
from . import sanmon
from .chichibu import roundwood
from .garan import place, slope
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock


def bolster():
    """Axle drops into an inverted fork; opposed keys close both leg eyes."""
    yield 'axletree',block(-2,2,.8,1.2,-.22,.22)
    yield 'fork',cut_stock([-.44,-.17,.17,.44],[.44,.6,.8,1.2,1.52],[-.54,-.22,.22,.54],
                           lambda i,j,k:j==3 or k!=1 and (i,j)!=(1,1))
    for lo in (.6,.7):
        m = block(-.17,.17,lo,round(lo+.1,1),-.79,.79)
        v = m.vertices
        seam = np.isclose(v[:,1],.7)
        v[seam,1] += .08*v[seam,2]
        yield 'cotter' if lo==.6 else 'counterkey',m


def truck():
    yield from bolster()
    for side in (-1,1):
        for role,r,length,x,bore in [('journal',.18,.56,2.28,0),('wheel',1,.42,2.26,.185),
                                     ('tyre',1.01,.4,2.26,1),('stop',.25,.09,2.515,.18)]:
            m = roundwood(r,length,0,-length/2,0,bore)
            m.vertices[:] = m.vertices[:,[1,0,2]]*[1,-1,1]+[side*x,1,0]
            yield role,m
    yield 'thrust',roundwood(.42,.54,0,1.52,0)
    yield 'kingpin',roundwood(.21,.44,0,2.06,0)
    yield 'socket',roundwood(.4,.44,0,2.06,0,.215)


def float_house():
    for z in (-2,2):
        yield from place(truck(),0,z)
        yield 'transom',block(-2.9,2.9,2.5,2.84,z-.43,z+.43)
    for x in np.linspace(-2.65,2.65,7):
        yield 'runner',block(x-.13,x+.13,2.84,3.14,-3.5,3.5)
    for j in range(28):
        yield 'board',block(-3.2,3.2,3.14,3.3,j/4-3.5,j/4-3.25)
    for s in (-1,1):
        for x in (-2.4,0,2.4):
            yield 'mast',block(x-.18,x+.18,3.3,7.5,s*2.5-.18,s*2.5+.18)
            yield from place(mitesaki(0,15,0,s),x,s*2.5,scale=.5)
        yield 'plate',block(-3,3,8.4,8.62,3.2*s-.15,3.2*s+.15)
        for y in (4.25,6.9):
            yield 'rail',block(-3,3,y,y+.16,3*s-.08,3*s+.08)
        for x in np.linspace(-2.88,2.88,25):
            yield 'picket',block(x-.045,x+.045,3.3,4.25,3*s-.045,3*s+.045)
        for x in np.linspace(-2.7,2.7,10):
            yield 'lamp',roundwood(.225,.78,x,6.12,3*s)
        yield 'brocade',block(2.6*s-.05,2.6*s+.05,3.3,7.5,-2.5,2.5)
        for z in np.linspace(-2.4,2.4,21):
            yield 'gold',block(2.68*s-.03,2.68*s+.03,3.3,7.5,z-.028,z+.028)
    yield from sori(4.4,4,3.8,2.4,8.5,rows=9)
    yield 'ridge',block(-.72,.72,10.9,11.22,-.26,.26)
    yield 'spire',roundwood(.12,3,0,11.22,0)
    for j in range(9):
        yield 'gold',roundwood(.6-.05*j,.09,0,11.45+.29*j,0,.12)


def members():
    for n in range(5):
        z = 14*n
        yield 'road',block(-17,17,-1,n-.01,z-5,z+5)
        yield slope('ramp',-17,17,z+5,z+9,lambda x,t:n-.31+(t-z-5)/4,.3)
        for s in (-1,1):
            for role,m in place(float_house(),8*s,z):
                yield role,m.apply_translation([0,n,0])
    yield 'terrace',block(-28,28,-1,4.99,65,99)
    for role,m in sanmon.members():
        yield role,m.apply_translation([0,4.99,82])
    # Lower skirt stops outside the balcony rails, leaving a clear central well.
    yield from place(sori(18,11,3.4,1.85,13.97,rows=8),0,82)
