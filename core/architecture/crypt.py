"""Nine square groin vaults under the crossing and choir, with opposed descents."""
from math import cos, pi, sin

import numpy as np
import trimesh


FLOOR = -4.05
DATUM = .3-FLOOR
SPRING = -1.95


def subtract_wells(pieces, cross, rect, reliquary=False):
    from .cathedral import _clip_convex, _poly_area
    masks = [rect(-30,30,-100,cross+1.2), rect(-30,30,cross+2.8,100)]
    masks.extend(rect(a,b,cross+1.2,cross+2.8) for a,b in [(-30,-13.5),(-6,6),(13.5,30)])
    if reliquary:
        masks[1] = rect(-30,30,cross+2.8,cross+3.4)
        masks.append(rect(-30,30,cross+10.15,100))
        masks.extend(rect(a,b,cross+3.4,cross+10.15)
                     for a,b in [(-30,-9),(-7.2,7.2),(9,30)])
    return [p for piece in pieces for mask in masks
            if len(p := _clip_convex(piece,mask)) >= 3 and _poly_area(p) > 1e-7]


def groin(c, x, z):
    # Intersect two elliptical barrels. In each octant the smaller offset
    # determines the soffit. Stop at the square abacus rather than a point.
    beds = [(1.55*sin(i*pi/16), SPRING+1.65*cos(i*pi/16)) for i in range(9)]
    for sx in (-1,1):
        for sz in (-1,1):
            for swap in (False,True):
                for i, pair in enumerate(zip(beds,beds[1:])):
                    # Integral deeper diagonal strip and two adjoining web stones.
                    for j in range(3):
                        vertices = []
                        for u, y in pair:
                            cuts = [u,u+.18,1.09+u/2,2]
                            for v in cuts[j:j+2]:
                                a,b = (v,u) if swap else (u,v)
                                for h in (y-.14 if not j else y, y+.3):
                                    vertices.append((x+sx*a,h,z+sz*b))
                        c.mesh('vault_web' if j else 'vault_rib',trimesh.convex.convex_hull(vertices),
                               register='crypt', course=i, octant=(sx,sz,swap), bay=(x,z))


def undercroft(c):
    tag = dict(register='crypt')
    for i in range(13):
        for j in range(13):
            c.add('floor',(i-6,FLOOR-.15,c.cross+j),(1,.3,1),**tag)
    for x in (-6,-2,2,6):
        for offset in (0,4,8,12):
            z = c.cross+offset
            for k,(base,top,w) in enumerate([(FLOOR,-3.8,.88),(-3.8,-3.65,.74),
                    (-3.65,-3.2,.62),(-3.2,-2.75,.62),(-2.75,-2.3,.62),
                    (-2.3,-2.09,1.26),(-2.09,-1.65,.9),
                    (-1.65,-1.1,.9),(-1.1,-.55,.9),(-.55,0,.9)]):
                c.add('nave_pier',(x,(base+top)/2,z),(w,top-base,w),course=k,**tag)
    for x in (-4,0,4):
        for dz in (2,6,10):
            groin(c,x,c.cross+dz)
    rise = (c.b-FLOOR)/25
    for side in (-1,1):
        def wall(x,z,w,d):
            c.ashlar('wall_spandrel',(side*x,FLOOR/2,c.cross+z),(w,-FLOOR,d),**tag)
        if not c.reliquary or side < 0:
            wall(0,6+side*6.75,13,.5)
        wall(6.75,.35,.5,1.7)
        if c.reliquary:
            wall(6.85,6,.7,6.4)
            wall(6.85,12,.7,1)
        else:
            wall(6.75,7.65,.5,9.7)
        for dz in (.95,3.05):
            wall(10.25,dz,6.5,.5)
        wall(13.75,2,.5,2.6)
        for i in range(25):
            x = side*(6.15+i*.3)
            z = c.cross+2
            if i >= 2:
                w = .4 if i == 2 else .3
                c.add('floor',(x-side*(w-.3)/2,FLOOR-.15,z),(w,.3,1.6),**tag)
            if i:
                c.ashlar('wall_spandrel',(x,FLOOR+i*rise/2,z),(.3,i*rise,1.6),**tag)
            c.add('approach_step',(x,FLOOR+(i+.5)*rise,z),(.3,rise,1.6),step=i,**tag)
    if c.reliquary:
        from .reliquary import shrine_walk
        shrine_walk(c)


def accessible(c, boxes):
    """Require support and two metres of headroom on both flights and across the hall."""
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    rise = (c.b-FLOOR)/25
    path = [(i*.3,FLOOR) for i in range(-19,20)]
    path += [(s*(6.15+i*.3),FLOOR+(i+1)*rise) for s in (-1,1) for i in range(26)]
    for x,y in path:
        y = min(y,c.b)
        footprint = (hi[:,0]>x-.13)&(lo[:,0]<x+.13)&(hi[:,2]>c.cross+1.55)&(lo[:,2]<c.cross+2.45)
        if not np.any(footprint & (abs(hi[:,1]-y)<1e-4)) or np.any(
                footprint & (lo[:,1]<y+2) & (hi[:,1]>y+1e-4)):
            return False
    return True
