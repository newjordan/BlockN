"""python -m scripts.otaru_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otaru import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(kawara='923f32',cord='146568',stave='ac5c32',siding='533328',
                  axle='326669',lip='412b29',sweep='df9841',rail='bc702b')
    path = OUT/'otaru.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.49,1],[0,9,3],80,None),
             ('interior',[.45,.43,1],[0,7,0],34,None),
             ('section',[0,0,1],[0,12,0],28,None),
             ('joinery',[.42,.84,1],[5,1.25,24],5.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9)&(abs(z)<16.19)&(y<15.1)&~np.isin(roles,["siding","renji","plaster","king","rafter","kawara"])
        if i==2:
            return (z<.25)&(abs(x)<10)
        if i==3:
            keep = (abs(x-5)<1.1)&(z>22)&np.isin(roles,['axle','stave','kusabi','lip'])
            for role,r,h in [('kusabi',.34,1.32),('stave',1.,0),('lip',1.,0)]:
                mask = keep&(roles==role)
                a = np.round(np.arctan2(x[mask]-5,z[mask]-24)*4/np.pi)*np.pi/4
                tri[mask] += np.column_stack((r*np.sin(a),np.full_like(a,h),r*np.cos(a)))[:,None,:]
            return keep
        return np.ones(len(tri),bool)
    compare('otaru',tri,rgb,views,filters)


if __name__=='__main__':
    main()
