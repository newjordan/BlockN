"""python -m scripts.vestfjord_plates [--reload]"""
import sys
import numpy as np
from core.architecture.vestfjord import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(head="b35620",spine="167c78",butterfly="ffbc12",red="ae231b",ochre="ce5325",trim="ffe8c6",cod="e7c38a",haddock="bd905d",sea="38758c",quay="78746c",rake="a87546",shutter="572721")
    path = OUT/'vestfjord.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.52,-1],[0,10,0],104,None),
             ('interior',[.5,.29,-1],[28,9,-7],24,None),
             ('section',[0,0,-1],[0,12,0],78,None),
             ('joinery',[.94,.79,-.69],[9,24.55,-20],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>20)&(y<14.45)&(z>-16.3)&(roles!='ochre')
        if i==2:
            return (z>=-.5)&(z<3.9)
        if i==3:
            keep = (x>0)&(z<-18)&np.isin(roles,['head','spine','butterfly'])
            tri[keep&(roles=='butterfly')] += [0,2,0]
            tri[keep&(roles=='head')] -= [0,.92,0]
            return keep
        return np.ones(len(tri),bool)
    compare('vestfjord',tri,rgb,views,filters)


if __name__=='__main__':
    main()
