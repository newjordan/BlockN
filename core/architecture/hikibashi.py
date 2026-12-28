"""Hikibashi — double-deck sliding fortress crossing. Metres, Y up."""
import numpy as np
import trimesh
from . import tenshukaku
from .garan import place
from .kigumi import block
from .uto import bored


def runner():
    # Stitch five bored lengths into a continuous timber, without internal caps.
    pieces = []
    for i in range(5):
        x = 6+3*i
        left = -1.5 if i else -6
        right = 1.5 if i<4 else 6
        m = bored(left/3,right/3,-.2,.2,-.36,.36,0).apply_scale([3,3,1])
        ends = m.triangles[:,:,0]
        omit = ((i>0)&np.isclose(ends,left).all(1)) | ((i<4)&np.isclose(ends,right).all(1))
        m.update_faces(~omit)
        pieces.append(m.apply_translation([x,0,0]))
    beam = trimesh.util.concatenate(pieces)
    beam.merge_vertices()
    return beam


def guide(index):
    if index not in range(5):
        raise ValueError('five locking stations')
    yield 'runner',runner().apply_translation([3*index,0,0])
    yield 'sole',block(12,36,-1,-.6,-.72,.72)
    for z in (-.72,.36):
        jaw = bored(-2,6,-.2,.16,z,z+.36,0).apply_scale([3,3,1])
        yield 'jaw',jaw.apply_translation([18,0,0])
    yield 'lockbolt',block(17.88,18.12,-.12,.12,-1,1)


def leaf():
    for y in (1,5):
        for j in range(96):
            yield 'plank',block(j/4,(j+1)/4,y,y+.16,-4,4)
        for j in range(9):
            x = .2+2.95*j
            yield 'cross',block(x-.2,x+.2,y-.4,y,-4,4)
            for z in (-3.3,3.3):
                yield 'bent',block(x-.16,x+.16,y+.16,y+(3.08 if y==1 else 3.6),z-.16,z+.16)
        for z in (-3.3,3.3):
            for h in (.6,1.25):
                yield 'baluster',block(0,24,y+h,y+h+.14,z-.32,z-.16)
            for j in range(8):
                a = .36+2.95*j
                m = block(a,a+2.63,y+.16,y+.44,z-.13,z+.13)
                t = (m.vertices[:,0]-a)/2.63
                m.vertices[:,1] += (2.64 if y==1 else 3.16)*(t if j%2 else 1-t)
                yield 'web',m
    for z in (-3.3,3.3):
        yield 'chord',block(0,24,4.24,4.6,z-.2,z+.2)
        yield 'plate',block(0,24,8.6,8.79,z-.2,z+.2)
    for j in range(48):
        for side in (-1,1):
            for k in range(10):
                a,b = sorted([side*k*.48,side*(k+1)*.48])
                tile = block(j/2,(j+1)/2,8.94,9.09,a,b)
                tile.vertices[:,1] += 2.1*(1-abs(tile.vertices[:,2])/4.8)**2-2.1*(1-3.3/4.8)**2
                if j%2 == 0:
                    rib = tile.copy()
                    rib.vertices[:,0] = j/2+.18+.28*(rib.vertices[:,0]-j/2)
                    yield "roofrib",rib.apply_translation([0,-.15,0])
                yield 'kawara',tile
    yield 'ridge',block(0,24,10.82,11.18,-.24,.24)


def bank(index):
    for j in range(8):
        x = 12-j*.55
        yield 'crag',block(x,44,-4-3*j,-1-3*j,-9,39)
    yield 'terrace',block(12,44,-1,1.16,4,39)
    for role,m in place(tenshukaku.members(),28,22):
        yield role,m.apply_translation([0,1.16,0])
    for z in (-3,0,3):
        yield from place(guide(index),0,z)
    yield from place(leaf(),3*index,0)


def members(index=0):
    yield 'river',block(-8,8,-27,-24,-15,45)
    for role,m in bank(index):
        other = m.copy()
        other.vertices[:,0] *= -1
        other.invert()
        yield role,m
        yield role,other
