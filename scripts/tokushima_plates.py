"""python -m scripts.tokushima_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tokushima import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='39768b',stage='e8b66c',seat='b63b27',leg='ad512c',leaf='efa645',
                  axle='ffdc78',lantern='ff4422',paper='fff1b4',arm='c94724',post='92321e')
    path = OUT/'tokushima.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,1.2,-.32],[0,4,0],91,None),
             ('interior',[.37,.6,-1],[0,4,18],13,None),
             ('section',[1,0,0],[0,5,20],20,None),
             ('joinery',[1,.42,-.74],[.895,2.25,14.7],.96,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>14)&(y<7.4)&(roles!='kawara')
        if i==2:
            keep = (tri[:,:,0].min(1)<0)&(z>9)&(x>-2.4)
            tri[keep,:,0] = np.minimum(tri[keep,:,0],0)
            return keep
        if i==3:
            keep = (z>14)&(z<15)&(x>0)&(x<1.2)&np.isin(roles,['leg','leaf','axle'])
            tri[keep&(roles=='leg')] -= [.16,0,0]
            tri[keep&(roles=='axle')] += [.22,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('tokushima',tri,rgb,views,filters)


if __name__=='__main__':
    main()
