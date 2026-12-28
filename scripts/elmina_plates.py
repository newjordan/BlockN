"""python -m scripts.elmina_plates [--reload]"""
import sys
import numpy as np
from core.architecture.elmina import members, TILT
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='428892',palm='ce994d',gold='ffce33',red='da3826',green='308860',
                  blue='275492',ivory='fff6d2',drift='ffb324',foot='db4c22',jaw='338688',
                  wedge='c87a40',pad='fedb91',rib='633521',way='ad5632',beam='a06946')
    path = OUT/'elmina.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.64,1],[0,1,0],84,None),
             ('interior',[.6,1,.49],[0,0,10],20,None),
             ('section',[0,0,1],[0,.5,10],12,None),
             ('joinery',[.58,.44,1],[1.55,-.69,10],4.6,None)]

    original = tri.copy()
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<5.3)&(z>1)&(z<20)&(roles!='sea')
        if i==2:
            local = tri @ TILT[:3,:3]
            depth = local[:,:,2]
            keep = (abs(x)<5.3)&(depth.min(1)<10.1)&(depth.max(1)>8.9)&(roles!="sea")
            tri[keep] = local[keep]
            return keep
        if i==3:
            tri[:] = original
            x,y,z = tri.mean(1).T
            keep = (x>0)&(x<3)&(abs(z-10)<1)&np.isin(roles,['jaw','foot','drift','pad','wedge'])
            tri[keep&(roles=='drift')] += [1.37,0,0]
            tri[keep&(roles=='foot')] += [0,-.2,1.1]
            tri[keep&np.isin(roles,['pad','wedge'])] += [0,.42,0]
            return keep
        return np.ones(len(tri),bool)
    compare('elmina',tri,rgb,views,filters)


if __name__=='__main__':
    main()
