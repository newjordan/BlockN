"""Split finials and open stone watercourses for cathedral rampant arches."""
import numpy as np
from core.architectural_geometry import extrude_profile


def spillway(c, ring, outer, z, sign):
    t = c.t
    top = ring[-1][2][1]

    def cut(tag, profile, depth, offset=0):
        mesh = extrude_profile(profile, depth*t).apply_translation([0, 0, z+offset*t])
        c.mesh('buttress_cap', mesh, register=tag, side=sign, bay_z=z)

    # Each gutter sole bears directly on a voussoir. Beyond the skewback
    # the top continues to fall but the underside beds flat on the pier.
    path = [ring[0][3], *(q[2] for q in ring)]
    for k in range(1, 4):
        path.append((path[-1][0]+sign*1.5*t, top))
    for i, ((a, y), (b, v)) in enumerate(zip(path, path[1:])):
        h = y+t*(.36-.06*max(0, i-len(ring)))
        j = v+t*(.36-.06*max(0, i+1-len(ring)))
        cut('invert', [(a,y),(b,v),(b,j),(a,h)], 1.1)
        for s in (-1, 1):
            cut('kerb', [(a,h),(b,j),(b,j+.38*t),(a,h+.38*t)], .22, s*.44)

    # Three spreading courses below each projecting mouth.
    edge = outer+sign*c.w*.0145
    for k in range(3):
        y = top-(3-k)*.45*t
        a = edge+sign*k*.67*t
        b = a+sign*.67*t
        cut('console', [(edge,y),*([(a,y)] if k else []),(b,y+.35*t),(b,y+.45*t),(edge,y+.45*t)], .96)
    for s in (-1, 1):
        center = z+s*1.22*t
        c.profiled_prism('buttress_cap', outer, top-.94*t, center, 1.85*t, 1.28*t,
                         .94*t, ((0,.48),(.7,1),(1,1)))
        c.spire(outer, top, center, 1.12*t, c.h*.077, 'pinnacle')


def flows(triangles, c, z, sign):
    """Sample vertical intersections along the thalweg, including the lip.

    The highest surface in the gutter envelope must be the sloping bed;
    a missing sole exposes a much lower arch or an empty drop.
    """
    from .flyingbuttress import rampant_ring
    t = c.t
    top = c.b+c.h*.31
    depth = min(.42, t*.86)
    start = (sign*(c.n+.7*t), c.eave-c.h*.04)
    end = (sign*(1.2*c.outer-.0145*c.w), top-depth)
    ring = list(rampant_ring(start, end, depth))
    path = [ring[0][3], *(q[2] for q in ring)]
    bed = [(x,y+.36*t) for x,y in path]
    bed.extend((end[0]+sign*k*1.5*t,top+(.36-.06*k)*t) for k in (1,2,3))
    zs = triangles[:,:,2]
    tri = triangles[(zs.min(1)<=z)&(zs.max(1)>=z)]
    a, b, d = tri.transpose(1,0,2)
    u, v = b-a, d-a
    det = u[:,0]*v[:,2]-u[:,2]*v[:,0]
    det[abs(det)<1e-10] = np.nan
    for (x0,h0), (x1,h1) in zip(bed, bed[1:]):
        if h1 >= h0:
            return False
        for f in (.23,.51,.79):
            x, h = x0+f*(x1-x0), h0+f*(h1-h0)
            dx, dz = x-a[:,0], z-a[:,2]
            p = (dx*v[:,2]-dz*v[:,0])/det
            q = (dz*u[:,0]-dx*u[:,2])/det
            y = a[:,1]+p*u[:,1]+q*v[:,1]
            hits = y[(p>=-1e-6)&(q>=-1e-6)&(p+q<=1.000001)&(y<h+.38*t)]
            if not len(hits) or abs(max(hits)-h)>1e-4:
                return False
    return True
