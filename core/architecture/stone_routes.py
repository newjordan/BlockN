"""Triangle-level paving and clearance checks for inclined and curved walks."""
import numpy as np


def blocked(tri,samples):
    lo,hi = tri.min(1),tri.max(1)
    # Group by storey to avoid scanning an entire tower for every footfall.
    groups = {}
    for x,z,y in samples:
        groups.setdefault(int(y),[]).append((x,z,y))
    for level,points in groups.items():
        ids = (lo[:,1]<level+3)&(hi[:,1]>level-1e-4)
        yield from _rays(tri[ids],lo[ids],hi[ids],points)


def _rays(tri,lo,hi,samples):
    for x,z,y in samples:
        hit = (lo[:,0]<=x+1e-5)&(hi[:,0]>=x-1e-5)&(lo[:,2]<=z+1e-5)&(hi[:,2]>=z-1e-5)
        a,b,c = tri[hit].transpose(1,0,2)
        b,c = b-a,c-a
        det = b[:,0]*c[:,2]-c[:,0]*b[:,2]
        det[abs(det)<1e-9] = np.nan
        u = ((x-a[:,0])*c[:,2]-(z-a[:,2])*c[:,0])/det
        v = ((z-a[:,2])*b[:,0]-(x-a[:,0])*b[:,2])/det
        h = (a[:,1]+u*b[:,1]+v*c[:,1]-y)[(u>=-1e-5)&(v>=-1e-5)&(u+v<=1.00001)]
        if not (abs(h)<1e-5).any() or ((h>.001)&(h<2)).any():
            yield x,z,y,h
