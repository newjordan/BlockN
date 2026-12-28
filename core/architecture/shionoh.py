"""Shio-noh: three tide-following log rafts. Prescribed water height, metres Y up."""
from math import pi
import trimesh
from .garan import place
from .itsukushima import sanctuary, fence
from .kigumi import block
from .nohgaku import gallery, stage
from .woolhall import cut_stock


STATIONS = (-18,-6,6,18)


def clamp():
    """Two mortised half-bearers and two double-ended cross cheeks around a pile."""
    for z in (-.54,.54):
        yield 'fork',cut_stock([-14.5,-.62,-.46,.46,.62,.96],[-.6,-.48,-.12,0],
                              [z-.2,z+.2],lambda i,j,k: j!=1 or i not in (1,3))
    for x in (-.54,.54):
        yield 'cheek',cut_stock([x-.2,x-.08,x+.08,x+.2],[-.6,-.48,-.39,-.21,-.12,0],
                               [-1.04,-.9,-.74,-.34,.34,.74,.9,1.04],
                               lambda i,j,k: k==3 or i==1 and 1<=j<=3
                               and not (j==2 and k in (1,5)))
        for z in (-.82,.82):
            for upper in (False,True):
                m = block(-.34,.34,-.39,-.21,z-.08,z+.08)
                u,y,_ = m.vertices.T
                mask = y < -.3 if upper else y > -.3
                y[mask] = -.3+.16*u[mask]
                yield 'kusabi',m.apply_translation([x,0,0])


def raft(tide):
    # Flat octagon crowns touch the bearer soffits. Fixed piles clear jaws by 40 mm.
    log = trimesh.creation.cylinder(radius=.5,height=48,sections=8)
    log.apply_transform(trimesh.transformations.rotation_matrix(pi/8,[0,0,1]))
    for x in range(-12,13):
        yield 'float',log.copy().apply_translation([x,tide-.6-log.bounds[1,1],0])
    for z in STATIONS:
        for side in (-1,1):
            x = 14.5*side
            yield 'guide',block(x-.3,x+.3,-6,2.3,z-.3,z+.3)
            yield 'stop',block(x-.91,x+.91,2.3,2.6,z-.91,z+.91)
            yield 'gilt',block(x-.55,x+.55,2.6,2.76,z-.55,z+.55)
            for role,m in place(clamp(),x,z,1-side):
                yield role,m.apply_translation([0,tide,0])
    for z in range(-23,24,2):
        yield 'bearer',block(-13,13,tide-.6,tide,z-.2,z+.2)
    for i in range(53):
        x = -13+i*.5
        yield 'joist',block(max(-13,x-.1),min(13,x+.1),tide,tide+.24,-24,24)
    for i in range(192):
        z = -24+i*.25
        for x in range(-13,13,6):
            yield 'deck',block(x,min(x+6,13),tide+.24,tide+.36,z,z+.25)


def court():
    yield from place(stage(),0,-8,scale=1.65)
    yield from place(sanctuary(),0,15)
    for s in (-1,1):
        yield from place(gallery(10),20*s,-20*s,2-s)
        yield from place(fence(48),44*s,-24,1)
        # Three flush crossings to each audience raft between the pile stations.
        for z in (-12,0,12):
            for edge in (-2.84,2.84):
                x = 16*s+edge
                yield "ledger",block(x-.16,x+.16,-.54,-.36,z-2,z+2)
            for j in range(-2,3):
                yield 'stringer',block(16*s-3,16*s+3,-.36,-.1,z+j*.9-.1,z+j*.9+.1)
            for j in range(24):
                x = 16*s-3+j*.25
                yield 'walk',block(x,x+.25,-.1,0,z-2,z+2)
            for dz in (-1.95,1.95):
                yield from place(fence(6),16*s-3,z+dz)


def members(tide=0):
    if not -1.5 <= tide <= 1.5:
        raise ValueError('outside pile travel')
    for x in (-32,0,32):
        yield from place(raft(tide),x,0)
    for role,m in court():
        yield role,m.apply_translation([0,tide+.36,0])
