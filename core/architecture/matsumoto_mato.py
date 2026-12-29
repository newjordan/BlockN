"""Matsumoto Mato — imagined winter archery bailey, metres Y up.
Paired cranks carry a plumb target spine through a travelling salute.
"""
import numpy as np
import trimesh
from . import renritsu, tenshukaku
from .garan import place, gallery
from .kigumi import block
from .kiso_kujaku import turned
from .woolhall import cut_stock

SITES = [(x-2,3,-19) for x in range(-32,33,8)]
THROWS = (-.7,.7)
LENGTH = 2.35


def standard(w=.08):
    """Two through-stubs locked by transverse square oak drifts."""
    ys = [-3]+[y+t for y in THROWS for t in (-.2,-w,w,.2)]+[1.25]
    yield 'standard',cut_stock([-.42,-.2,.2,.42],ys,[-.4,-w,w,.4],
        lambda i,j,k:not (i==1 and j%4 in (1,2,3) or k==1 and j%4==2))
    for y in THROWS:
        yield 'stub',cut_stock([-.2,.2],[y-.2,y-w,y+w,y+.2],[-.4,-w,w,.52],
                               lambda i,j,k:not (j==k==1))
        yield 'drift',block(-.56,.56,y-w,y+w,-w,w)
        yield 'journal',turned(-.82,-.4,.14).apply_translation([0,y,0])
        yield 'head',turned(-.82,-.74,.22,.14).apply_translation([0,y,0])


def eye(a,b,r,axis,end):
    # Flatten the outboard arc into a long tenon with a broad end face.
    m = turned(a,b,.245,r+.005)
    v = m.vertices[:,axis]
    v[v>.17] = end
    return m


def crank():
    yield 'arm',eye(-.73,-.41,.14,0,LENGTH+.18)
    yield 'pin',turned(-1.15,-.73,.11).apply_translation([LENGTH,0,0])
    yield 'nut',turned(-1.15,-1.07,.19,.11).apply_translation([LENGTH,0,0])


def fan():
    for y in THROWS:
        yield 'eye',eye(-1.06,-.74,.11,1,.7).apply_translation([0,y,0])
    # Bridge the lower eye to the underside of the upper one via a face batten.
    yield 'spine',block(-.12,.12,-.39,1.4,-1.21,-1.06)
    for j in range(-12,13):
        angle = np.deg2rad(6*j)
        rot = trimesh.transformations.rotation_matrix(angle,[0,0,1])
        for role,a,b in [('gold',.12,.96),('paper' if j%2 else 'ivory',.96,2.26),
                         ('red',2.26,2.42),('gold',2.42,2.48)]:
            m = block(-1,1,a,b,-1.31,-1.21)
            m.vertices[:,0] *= m.vertices[:,1]*np.tan(np.pi/60)
            yield role,m.apply_transform(rot).apply_translation([0,1,0])
    for j,(role,r) in enumerate([('ink',.67),('paper',.53),('red',.39),('gold',.18)]):
        yield role,turned(-1.35-.04*j,-1.31-.04*j,r).apply_translation([0,2.58,0])


def groups():
    for x,y,z in SITES:
        for h in THROWS:
            yield [x,y+h,z],crank()
        yield [x+LENGTH,y,z],fan()


def members():
    yield from tenshukaku.members()
    for s in (-1,1):
        yield from place(renritsu.turret(s,False,3),32*s,0)
        yield from place(gallery(-16,16),39*s,-24,1)
    yield 'snow',block(-42,42,-.45,0,-46,-14)
    yield from place(gallery(-36,36),0,-43)
    for x,y,z in SITES:
        for role,m in standard():
            yield role,m.apply_translation([x,y,z])
        for j in range(24):
            u = x-1+.25*j
            yield 'board',block(u,u+.25,0,.2,-41,-39)
        for j in range(18):
            u = x-2+4*j/9
            yield 'straw',block(u,u+.44,0,6,-16,-15)
            yield 'snow',block(u,u+4/9,6,6.13,-16,-15)
    for p,parts in groups():
        for role,m in parts:
            yield role,m.apply_translation(p)
