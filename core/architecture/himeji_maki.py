"""Himeji Maki — imaginary siege theatre before the linked keep, metres Y up.
A square drive through octagonal hinoki drums. Free rope spans only; prescribed
motion over circular end sheaves, not a simulation of friction or winding.
"""
import numpy as np
import trimesh
from . import renritsu
from .garan import place
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock

SITES = [(20+22*i,-52+5*abs(i)) for i in range(-2,3)]


def sleeve(x,width,r,inner,*,square=False,outer_square=False,n=32):
    m = trimesh.creation.annulus(inner,r,width,sections=n)
    for v in m.vertices:
        bore = np.linalg.norm(v[:2]) < (r+inner)/2
        if (square if bore else outer_square):
            v[:2] *= (inner if bore else r)/max(abs(v[:2]))
        v[:] = x+v[2],12+v[0],v[1]
    return m


def drum(a=.32):
    if not .29<=a<=.4:
        raise ValueError('drive half-width')
    yield 'drive',block(-6,6,12-a,12+a,-a,a)
    yield 'barrel',sleeve(0,8,.72,a,square=True,n=8)
    for s in (-1,1):
        yield 'wheel',sleeve(4.5*s,1,.95,a,square=True)
        yield 'flange',sleeve(5.15*s,.3,1.1,a,square=True)
        yield 'journal',trimesh.creation.cylinder(.27,segment=[[6*s,12,0],[7.4*s,12,0]],sections=32)


def grate():
    # Alternating cut faces leave full thickness at every crossing.
    xs = [i/10 for i in range(-55,56,10)]
    ys = [.5+i for i in range(6)]
    def grid(centres):
        return [v for c in centres for v in (c-.15,c+.15)]
    for x in xs:
        yield 'pale',cut_stock([x-.15,x+.15],[0,*grid(ys),6],[-1.15,-1,-.85],
                              lambda i,j,k:k==0 or j%2==0)
        for y in ys:
            yield 'stud',block(x-.09,x+.09,y-.09,y+.09,-1.21,-1.15)
    for y in ys:
        yield 'cross',cut_stock([-6.25,*grid(xs),6.25],[y-.15,y+.15],[-1.15,-1,-.85],
                               lambda i,j,k:k==1 or i%2==0)


def weights():
    for x in (-4.5,4.5):
        for i in range(10):
            yield 'ballast',block(x-.56,x+.56,7+i*.3,7.3+i*.3,.64,1.36)
        for s in (-1,1):
            yield 'strap',block(x-.12,x+.12,7,10,1+s*.41-.05,1+s*.41+.05)


def lines(z,y):
    for x in (-4.5,4.5):
        yield 'hemp',trimesh.creation.cylinder(.05,segment=[[x,y,z],[x,12,z]],sections=12)


GROUPS = (drum,grate,weights,lambda:lines(-1,6),lambda:lines(1,10))


def moving():
    for x,z in SITES:
        for group in GROUPS:
            yield from place(group(),x,z)


def tower():
    for s in (-1,1):
        yield 'bearing',sleeve(6.65*s,1.2,.75,.28,outer_square=True)
        yield 'pier',block(6.65*s-.6,6.65*s+.6,0,11.25,-.75,.75)
        guide = cut_stock([6,6.3,7.25],[0,11.25],[-1.42,-1.17,-.83,-.75],lambda i,j,k:i or k!=1)
        yield 'track',guide.apply_scale([s,1,1])
        for d in (-1,1):
            z = d*3.4
            for x in (s*6.65,s*8.6):
                yield 'pillar',block(x-.34,x+.34,0,14,z-.34,z+.34)
                yield from mitesaki(x,14,z,d)
                for y in range(1,14,2):
                    yield 'light',block(x-.25,x+.25,y,y+1,z+d*.68-.32,z+d*.68+.32)
            yield 'screen',block(s*7.625-.635,s*7.625+.635,0,14,z-.1,z+.1)
            for y in range(14):
                yield 'rail',block(s*7.625-.635,s*7.625+.635,y,y+.1,z-.2,z+.2)
        yield 'beam',block(-9,9,13.4,14,s*3.4-.32,s*3.4+.32)
    yield from sori(10.6,5.5,5.4,4,15.8,9)
    yield 'ridge',block(-5.4,5.4,19.76,20.25,-.14,.14)


def members():
    yield from renritsu.members()
    yield 'moat',block(-39,79,-1,-.35,-72,-15)
    for x,z in SITES:
        for i in range(56):
            for j in range(4):
                yield 'board',block(x-7+i*.25,x-6.75+i*.25,-.46,0,z-14+j*7,z-7+j*7)
        for s in (-1,1):
            yield 'ishi',block(x+8.5*s-1.5,x+8.5*s+1.5,-1,0,z-5,z+5)
        yield from place(tower(),x,z)
    yield from moving()
