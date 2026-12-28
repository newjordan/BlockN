"""Hikone-inspired ridge fortress. A lift-out span denies the eastern ward."""
import numpy as np
import trimesh
from . import renritsu as fort
from .kigumi import block
from .timberwright import through_bent


def pierced(left, right, station, z, width):
    # Lay a mortised upright on its side: post axis along the crossing.
    _, m, _ = through_bent(1, 0, left, right, station-.14, post_width=width,
                           depth=.8, rise=.28, tongue=.24)
    m.vertices[:] = m.vertices[:, [1,2,0]] + [0,6.2,z-1+width/2]
    return m


def draw_girder(z):
    halves = []
    for a,b,c in [(18,27,18.8),(27,36,35.2)]:
        m = pierced(a,b,c,z,.56)
        m.update_faces(~np.isclose(m.triangles[:,:,0],27).all(axis=1))
        halves.append(m)
    beam = trimesh.util.concatenate(halves)
    beam.merge_vertices()
    return beam


def crossing(*, unlocked=False, lift=0):
    if lift < 0 or (lift and not unlocked):
        raise ValueError('Withdraw all four cross keys before lifting')
    for x in (18.8,35.2):
        yield 'abutment',block(x-.8,x+.8,0,5.5,-2.5,2.5)
        yield 'bed',block(x-.8,x+.8,5.5,5.8,-2.5,2.5)
        for z in (-1.45,1.45):
            for side in (-1,1):
                yield 'fork',pierced(x-.8,x+.8,x,z+side*.42,.28)
            if not unlocked:
                yield 'drawKey',block(x-.14,x+.14,6.08,6.32,z-.74,z+.74)
    for z in (-1.45,1.45):
        yield 'drawGirder',draw_girder(z).apply_translation([0,lift,0])
    for i in range(30):
        x = 18.3+i*.6
        yield 'crossRail',block(x-.1,x+.1,6.6+lift,6.86+lift,-2.2,2.2)
    for i in range(72):
        x = 18+i*.25
        yield 'span',block(x,x+.25,6.86+lift,7+lift,-2.2,2.2)
        for z in (-2,2):
            yield 'pale',block(x+.07,x+.18,7+lift,8+lift,z-.055,z+.055)
    for z in (-2,2):
        yield 'guard',block(18,36,8+lift,8.17+lift,z-.12,z+.12)


def members(*, withdrawn=False):
    yield from fort.main_keep()
    for x,z,n in [(50,0,3),(50,28,2),(0,28,3)]:
        yield from fort.placed(fort.turret(1 if x else -1,bool(z),n),x,z)
    for x,z,length,turn in [(0,8.2,13.6,True),(6.2,28,37.6,False),
                            (50,6.2,15.6,True),(10.2,0,7.8,False),(36,0,7.8,False)]:
        yield from fort.placed(fort.watari(length,2 if not x or x==10.2 else 0),x,z,turn)
    for x in (17.92,36.08):
        yield "guard",block(x-.08,x+.08,12,12.16,-1.8,1.8)
        for i in range(-8,9):
            yield "pale",block(x-.06,x+.06,11,12,i*.2-.06,i*.2+.06)
    for role,m in crossing(unlocked=withdrawn):
        if not withdrawn or role in ('abutment','bed','fork'):
            yield role,m
    # Stepped rock spurs descend to a narrow stream. The rear gallery
    # follows the unbroken saddle above the head of the cleft.
    for i in range(12):
        y = -1.5*(i+1)
        for a,b in [(-17-i*.35,19.6+i*.44),(34.4-i*.44,60+i*.35)]:
            yield 'crag',block(a,b,y,y+1.5,-17-i*.3,38+i*.35)
        yield 'crag',block(19.6+i*.44,34.4-i*.44,y,y+1.5,19-i*.6,38+i*.35)
    yield 'stream',block(21,33,-18.4,-18,-25,15)
