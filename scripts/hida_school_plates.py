"""python -m scripts.hida_school_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_school import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbb32',mast='a34524',rail='c43116',pale='df9849',arm='ce6026',
                  pin='ef3821',cradle='ba6928',pattern='ffd78a',bench='9b4216',lantern='e6a13a',
                  plate='b52311',rafter='eaa451',soffit='b97a43')
    path = OUT/'hida_school.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.36,-1],[0,31,0],76,None),
             ('interior',[.49,.56,-1],[13,15,4],15,None),
             ('section',[0,0,-1],[0,31,0],73,None),
             ('joinery',[.54,.6,-1],[12.6,2,.52],4.7,None)]
    # Cut by whole stock, not individual faces. Recover centers from reloaded triangles.
    centers = np.empty((len(tri),3))
    for role in np.unique(roles):
        mask = roles==role
        n = {'cradle':324,'pattern':200}.get(role,12)
        parts = tri[mask].reshape(-1,n*3,3)
        centers[mask] = np.repeat((parts.max(1)+parts.min(1))/2,n,axis=0)
    x,y,z = centers.T

    def filters(i):
        if i==1:
            return (z>-.3)&(z<13)&(y<19)&(x>4)
        if i==2:
            return (z>-.05)&(z<2.7)
        if i==3:
            local = (x>10)&(abs(z-.77)<1.2)&(y<4)
            tri[local & (roles=='pattern'),:,1] += .93
            tri[local & (roles=='pin'),:,2] -= 1.48
            return local & np.isin(roles,['cradle','pattern','pin'])
        return np.ones(len(tri),bool)
    compare('hida_school',tri,rgb,views,filters)


if __name__=='__main__':
    main()
