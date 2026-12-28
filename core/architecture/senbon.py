"""Senbon: ten parallel vermilion ascents and three ridge shrines, Y up."""
import numpy as np
import trimesh
from . import ise
from .kigumi import block, wedged_bent


def gate():
    # Unite two hollow post sections at a common end ring, leaving both
    # mortises intact and both sets of opposed wedges independently removable.
    low = list(wedged_bent(1.65, 0, .2, 3.4))
    high = list(wedged_bent(1.65, 0, 3.25, 4.05))
    for i, x in enumerate((-1.65, 1.65)):
        lower = low[i][1]
        lower.vertices[np.isclose(lower.vertices[:,1],3.4),1] = 3.25
        post = trimesh.util.concatenate([low[i][1], high[i][1]])
        end = np.isclose(post.triangles[:, :, 1], 3.25).all(axis=1)
        post.update_faces(~end)
        post.merge_vertices()
        yield 'pillar', post
        yield 'ishi', block(x-.32,x+.32,0,.2,-.29,.29)
    for bent in (low, high):
        yield from bent[2:]
    yield 'plaque', block(-.22,.22,3.01,3.4,-.13,.13)
    yield 'kasagi', block(-1.85,1.85,4.05,4.25,-.29,.29)
    yield 'ink', block(-1.85,1.85,4.25,4.35,-.34,.34)
    for side in (-1, 1):
        for role, y, h, d in [('kasagi',4.05,.2,.29), ('ink',4.25,.1,.34)]:
            tip = block(*sorted([side*1.85,side*2.76]),y,y+h,-d,d)
            tip.vertices[:,1] += .22*(abs(tip.vertices[:,0])-1.85)
            yield role, tip


def members():
    stock = list(gate())
    for row in range(100):
        z, y = row*1.2, row*.32
        yield 'bank', block(-38,38,-1,y,z,z+1.2)
        for lane in range(10):
            x = (lane-4.5)*7
            for j in range(2):
                yield 'approach', block(x-2.45,x+2.45,y,y+.16*(j+1),z+j*.6,z+(j+1)*.6)
            for role, m in stock:
                yield role, m.copy().apply_translation([x,y+.16,z+.3])
    yield 'bank', block(-38,38,-1,32,120,169)
    for x in (-25,0,25):
        # Central flight continues up the saddle behind the side halls.
        height, front = (6,145) if not x else (2,125)
        yield 'terrace', block(x-12.5,x+12.5,32,32+height,front,169)
        for j in range(height*5):
            z = front-.42*(height*5-j)
            yield 'approach', block(x-4,x+4,32,32+(j+1)*.2,z,z+.42)
        for role, mesh in ise.sanctuary():
            yield role, mesh.apply_translation([x,32+height,front+13])
