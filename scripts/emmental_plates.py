"""python -m scripts.emmental_plates [--reload]"""
import sys
import numpy as np
from core.architecture.emmental import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fir='d48b4a',larch='904321',cream='ffdfad',red='ce291d',white='fff8df',
                  rust='b25030',brick='a74429',clay='d36a40',river='417e8d',cheese='ffbf42',
                  cheek='ab5021',cotter='ffbe45',rack='e79949',deck='d39965',post='a45324')
    path = OUT/'emmental.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1.28,.59,-1],[0,0,0],119,None),
             ('interior',[-1,.23,-.32],[3,3.6,0],18,(0,-3)),
             ('section',[-1,0,0],[0,2,0],40,(0,0)),
             ('joinery',[.7,.45,-1],[0,5,-4],6.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x<23)&(y>=-.2)&~np.isin(roles,["rust","clay","brick","rafter"])
        if i==2:
            return (x<25)&(roles!='river')
        if i==3:
            keep = (abs(x)<1)&(z<-3)&np.isin(roles,['cheek','cotter'])
            tri[keep & (roles=='cotter')] += [2.1,0,0]
            tri[keep & (roles=='cheek') & (x<0)] -= [1,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('emmental',tri,rgb,views,filters)


if __name__=='__main__':
    main()
