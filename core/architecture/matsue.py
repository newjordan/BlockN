"""Matsue-inspired black keep: paired cellar posts, siege well and entry tower."""
import numpy as np
from core.architectural_geometry import extrude_profile
from . import tenshukaku as dai
from .kigumi import block, wedged_bent, sori


def paired(x, z):
    # Split faces house three loose shear keys. Iron straps close around the pair.
    seats = (3.38, 4.5, 5.62)
    for s in (-1, 1):
        seam = [(0, 3)]
        for y in seats:
            seam.extend([(0,y),(.09*s,y),(.09*s,y+.16),(0,y+.16)])
        cheek = extrude_profile([*seam,(0,6.18),(.24*s,6.18),(.24*s,3)],.4)
        yield 'left' if s<0 else 'right', cheek.apply_translation([x,0,z])
    for y in seats:
        yield 'spline', block(x-.09,x+.09,y,y+.16,z-.24,z+.24)
        for s in (-1,1):
            u, v = x+s*.26, z+s*.22
            yield 'strap', block(x-.28,x+.28,y+.16,y+.26,v-.02,v+.02)
            yield 'return', block(u-.02,u+.02,y+.16,y+.26,z-.2,z+.2)


def well():
    # Cut the cellar slab right through; alternating crib courses line the shaft.
    for l,r,p,q in [(-11,-6.2,-9,9),(-3.8,11,-9,9),(-6.2,-3.8,-9,-1.2),(-6.2,-3.8,1.2,9)]:
        yield 'cellar', block(l,r,0,3,p,q)
    yield 'water', block(-6.2,-3.8,0,.2,-1.2,1.2)
    for k in range(18):
        y = .2+.2*k
        for s in (-1,1):
            a,b = (1.2,1) if k%2 else (1,1.2)
            yield 'crib', block(-5-a,-5+a,y,y+.2,s*1.1-.1,s*1.1+.1)
            yield 'crib', block(-5+s*1.1-.1,-5+s*1.1+.1,y,y+.2,-b,b)
    for x in (-6.1,-3.9):
        yield 'fork', block(x-.1,x+.1,3.8,5.45,-.1,.1)
    yield 'axle', block(-6.5,-3.5,5.45,5.67,-.11,.11)
    yield 'rope', block(-5.025,-4.975,.2,5.45,-.025,.025)


def turret():
    yield 'plinth', block(-5.2,5.2,0,2.88,-23.2,-14.8)
    for i in range(32):
        yield 'board', block(-5.2,5.2,2.88,3,-23.2+.2625*i,-23.2+.2625*(i+1))
    for i in range(16):
        z = -23.2+.3*(i-16)
        yield 'approach', block(-1.5,1.5,0,3*(i+1)/16,z,z+.3)
    end = -10-dai.batter(5)
    for x in (-1,1):
        for z in (-14.55,-14.2):
            yield "pier", block(x-.16,x+.16,0,2.54,z-.14,z+.14)
        yield 'bearer', block(x-.13,x+.13,2.54,2.88,-14.8,end)
    for l,r in zip(np.linspace(-14.8,end,13),np.linspace(-14.8,end,13)[1:]):
        yield 'bridge', block(-1.5,1.5,2.88,3,l,r)
    for k in range(2):
        y = 3+4*k
        for role,m in dai.walls(5,4,y,1,() if k else (0,2)):
            yield role,m.apply_translation([0,0,-19])
        for z in (-23,-21.8,-16.2,-15):
            yield from wedged_bent(5,z,y,y+3.18)
            yield 'keta', block(-5.2,5.2,y+3.18,y+3.52,z-.2,z+.2)
    for role,m in dai.stair(3,1):
        yield role,m.apply_translation([2.2,0,-19])
    for x in range(-5,6):
        if x!=3:
            yield 'joist', block(x-.1,x+.1,6.52,6.88,-23.2,-14.8)
    for i in range(42):
        z = -23.2+i*.2
        for l,r in ([(-5.2,2.2),(3.8,5.2)] if 9<=i<33 else [(-5.2,5.2)]):
            yield 'board', block(l,r,6.88,7,z,z+.2)
    for role,m in sori(6.6,5.6,1.45,.84,6.65,5):
        yield role,m.apply_translation([0,0,-19])
    for z in (-23,-15):
        yield 'gable', extrude_profile([(-5,10.52),(5,10.52),(0,13.02)],.2).apply_translation([0,0,z])
    for s in (-1,1):
        for i in range(48):
            z = -25+i*.25
            for j in range(13):
                x = j*.5
                tile = block(x,x+.5,13.02,13.18,z,z+.25)
                tile.vertices[:,1] -= tile.vertices[:,0]*.5
                yield 'kawara', tile.apply_scale([s,1,1])
    yield 'ridge', block(-.18,.18,13.18,13.52,-25.2,-12.8)


def members():
    for role,m in dai.members():
        if role in ('approach','cellar'):
            continue
        if role=='cellarpost':
            x,_,z = m.bounds.mean(0)
            yield from paired(x,z)
        else:
            yield ('lacquer' if role=='plaster' and m.bounds[0,1]<23 else role),m
    yield from well()
    yield from turret()
