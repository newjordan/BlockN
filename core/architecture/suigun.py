"""Suigun: triple vaulted naval arsenal below a linked watch court. Y up."""
import numpy as np
import trimesh
from . import himuro, sanmon, tenshukaku, zosen
from .garan import place
from .kigumi import block
from .uto import bored


def drum():
    # Twelve flats, square drive, twin transverse tusks tight to the end grain.
    _,hub = next(himuro.wheel())
    yield 'barrel',hub.apply_scale([2,.8,.8])
    halves = []
    for s in (-1,1):
        a,b = sorted((0,s*1.2))
        shaft = bored(a/2,b/2,-.08,.08,-.16,.16,s*.34).apply_scale([2,2,1])
        shaft.update_faces(~(shaft.triangles[:,:,0]==0).all(1))
        halves.append(shaft)
        yield 'tusk',block(s*.68-.08,s*.68+.08,-.08,.08,-.56,.56)
        for role,r in [('journal',.23),('bush',.36)]:
            m = (trimesh.creation.cylinder(r,.5,sections=32) if role=='journal'
                 else trimesh.creation.annulus(.23,r,.5,sections=32))
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
            yield role,m.apply_translation([1.45*s,0,0])
    axle = trimesh.util.concatenate(halves)
    axle.merge_vertices()
    yield 'axle',axle


def boom(links):
    if links not in range(6,33):
        raise ValueError('boom outside gate')
    top = 11.5-.32*links-.24
    yield 'boom',block(-7.8,7.8,top-.68,top,-19.15,-18.514)
    ring = trimesh.creation.torus(.2,.04,major_sections=24,minor_sections=8)
    for s in (-1,1):
        x = 5*s
        for role,m in drum():
            yield role,m.apply_translation([x,11.5,-18])
        for dx in (-1.45,1.45):
            yield 'hanger',block(x+dx-.24,x+dx+.24,11.86,14,-18.28,-17.72)
        # Orthogonal links touch at pitch 2(R-r). Terminal staples capture both ends.
        for i in range(links+1):
            m = ring.copy()
            if i%2:
                m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
            yield 'chain',m.apply_translation([x,11.5-.32*i,-18.832])
        yield 'cleat',block(x-.045,x+.045,11.58,11.66,-18.94,-18.792)
        staple = [('pin',block(-.04,.04,.08,.15,-.26,.26))]
        for d in (-.295,.295):
            staple.append(('staple',block(-.04,.04,0,.15,d-.035,d+.035)))
        for role,m in place(staple,x,-18.832,links%2):
            yield role,m.apply_translation([0,top,0])


def gate(links):
    yield from boom(links)
    for role,m in himuro.chamber():
        if role!='ice':
            yield role,m
    yield 'lintel',block(-9,9,14,15,-19,-17)
    for s in (-1,1):
        yield 'jamb',block(8.5*s-.5,8.5*s+.5,0,14,-19,-17)
        for i in range(16):
            yield 'quay',block(*sorted((9*s,18*s)),0,15,2*i-16,2*i-14)
        yield 'quay',block(*sorted((9*s,18*s)),0,15,-19,-16)
        yield 'spandrel',block(*sorted((8.6*s,9*s)),0,15,-17,-16.15)
        for i in range(17):
            z = i*2-16
            yield 'pier',block(*sorted((8.6*s,9*s)),0,15,z-.15,z+.15)
    for i in range(17):
        z = i*2-16
        yield 'summer',block(-8.6,8.6,13.6,15,z-.15,z+.15)
    for i in range(72):
        yield 'deck',block(i*.5-18,i*.5-17.5,15,15.32,-19,17)
    for role,m in zosen.slip(True):
        if role in ('rib','hull','wale','stem','keel','floor'):
            yield role,m.apply_scale(.62).apply_translation([0,-1.6,0])


def members():
    yield 'sea',block(-58,58,-3,0,-38,18)
    for x,n in [(-36,30),(0,22),(36,8)]:
        yield from place(gate(n),x,0)
        tower = tenshukaku.members() if x else sanmon.members()
        for role,m in place(tower,x,0):
            yield role,m.apply_translation([0,15.32,0])
