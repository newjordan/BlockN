"""Azuchi-inspired, not a reconstruction: four viewing galleries under a gilt octagon."""
from math import pi
import numpy as np
import trimesh

from . import tenshukaku as keep, yumedono
from .kigumi import block, sori, wedged_bent, tokyo

STAIR = -4.85


def gallery(a, b, y, bearing):
    # Two separate openings. Short joists on the well ends land on transverse girders.
    for x in np.linspace(-a+.12, a-.12, 21):
        if -6.71 < x < -2.99 or abs(x)<2.76:
            continue
        yield 'joist', block(x-.12,x+.12,y-.48,y-.12,-bearing,bearing)
    for x in (-6.47,-3.23,-2.52,2.52):
        yield 'trimmer', block(x-.12,x+.12,y-.48,y-.12,-bearing,bearing)
    for s in (-1,1):
        for j in range(7):
            x = (j-3)*.7
            lo,hi = sorted((s*2.4,s*b))
            yield 'stub', block(x-.1,x+.1,y-.48,y-.12,lo,hi)
            if j%2==0:
                yield 'stub', block(STAIR+x*.6-.1,STAIR+x*.6+.1,y-.48,y-.12,lo,hi)
    for lo,hi in [(-b,-2.4),(-2.4,2.4),(2.4,b)]:
        edges = np.linspace(lo,hi,round((hi-lo)/.24)+1)
        spans = [(-a,a)] if lo!=-2.4 else [(-a,-6.35),(-3.35,-2.4),(2.4,a)]
        for p,q in zip(edges,edges[1:]):
            for l,r in spans:
                yield 'board', block(l,r,y-.12,y,p,q)
    for i in range(4):
        rot = trimesh.transformations.rotation_matrix(i*pi/2,[0,1,0])
        for x in np.linspace(-2.5,2.5,21,endpoint=False):
            yield 'baluster',block(x-.035,x+.035,y,y+.93,-2.535,-2.465).apply_transform(rot)
        yield 'rail',block(-2.56,2.44,y+.93,y+1.06,-2.56,-2.44).apply_transform(rot)


def belvedere():
    # Adapt the dream hall's radial truss system, replacing the solid dais with an oculus.
    for i in range(8):
        rot = trimesh.transformations.rotation_matrix(i*pi/4,[0,1,0])
        for role,m in yumedono.bay(i):
            if role in ('board','plinth','step'):
                continue
            if role in ('paper','hip','fascia','lath','ring'):
                role = 'gold'
            yield role,m.apply_transform(rot).apply_scale(.72).apply_translation([0,22.784,0])
        for h in (23.22,24.04):
            yield 'vermilion',yumedono.sector(7.38,7.5,h,h+.1).apply_transform(rot)
        for x in np.linspace(-2.98,2.98,21):
            yield 'gold',block(x-.04,x+.04,23,24.04,-7.47,-7.41).apply_transform(rot)
    for role,r,lo,hi in [('crown',.72,34.016,34.55),('gold',.84,34.55,34.8),
                         ('spire',.12,34.8,36.2)]:
        yield role,yumedono.drum(r,lo,hi)
    for i in range(5):
        yield 'gold',yumedono.drum(.56-.08*i,34.8+i*.26,34.91+i*.26)
    yield 'gold',trimesh.creation.icosphere(2,.3).apply_translation([0,36.5,0])


def members():
    yield from keep.ishigaki()
    for k in range(5):
        y = 7+4*k
        a,b = (10.6-.7*k,8.6-.3*k) if k<4 else (7.6,7.6)
        bearing = b if not k else 8.9-.3*k
        for role,m in keep.stair(y-4,(-1)**k):
            yield role,m.apply_translation([STAIR,0,0])
        yield from gallery(a,b,y,bearing)
        if k==4:
            # Bridge the four corners below the diagonal inner shoes.
            for i in range(4):
                rot = trimesh.transformations.rotation_matrix(i*pi/2,[0,1,0])
                yield 'bridge',block(1.1,2.4,22.64,23,-2.4,-1.1).apply_transform(rot)
            yield 'landing', block(-6.35,-4.75,y-.12,y,-2.4,2.4)
            break
        for z in (-b,-3,3,b):
            for radius in (a,3):
                if radius==3 and abs(z)==b:
                    continue
                if radius==a and abs(z)==3:
                    # The inner bent alone spans the void; extend its cap to the walls.
                    for s in (-1,1):
                        yield 'jamb',block(s*a-.2,s*a+.2,y,y+3.18,z-.2,z+.2)
                else:
                    yield from wedged_bent(radius,z,y,y+3.18)
                if not k:
                    for s in (-1,1):
                        yield 'foot',block(s*radius-.2,s*radius+.2,3,6.18,z-.2,z+.2)
            yield 'keta',block(-a-.2,a+.2,y+3.18,y+3.52,z-.2,z+.2)
            if not k:
                yield 'sleeper',block(-a-.2,a+.2,6.18,6.52,z-.2,z+.2)
        yield from keep.walls(a,b,y,k+1)
        for s in (-1,1):
            for x in np.linspace(-a,a,11):
                yield from tokyo(x,y+3.52,s*b,s)
            yield 'purlin',block(-a-.2,a+.2,y+4.16,y+4.32,s*(b+.74)-.1,s*(b+.74)+.1)
        yield from sori(a+2,b+2,2.3 if k==3 else 2.7,1.36,y+3.97,8)
        if k in (0,2):
            yield from keep.hafu(-b-2,y+4.2,k==2)
    yield from belvedere()
