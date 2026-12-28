"""python -m scripts.waka_hourua_plates [--reload]"""
import sys
import numpy as np
from core.architecture.waka_hourua import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(wale='ae4320',boom='db9142',flax='ffe08a',post='ad3422',rib='ec8041',
                  lip='b63923',lagoon='527f89',band='ffd885',crest='f3bc4e',thatch='bb863e',
                  strut='bb3416',stringer='f2c173',king='a43516',pale='da993e')
    file = OUT/'waka_hourua.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.42,.56,-1],[0,12,0],178,None),
             ('interior',[.16,.1,-1],[13,11.5,6],30,None),
             ('section',[0,0,-1],[0,10,0],54,None),
             ('joinery',[.66,.68,-1],[5,9,0],4.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ((z>-5)&(z<31)&(x>1)&(x<25)&((roles!="thatch")|(z>10)))|((roles=='board')&(z>-10))
        if i==2:
            return (z>-.65)&(z<3)&(abs(x)<25)
        if i==3:
            return (abs(x-5)<2.1)&(abs(z)<2.1)&np.isin(roles,['boom','flax','wale'])
        return np.ones(len(tri),bool)
    compare('waka_hourua',tri,rgb,views,filters)


if __name__=='__main__':
    main()
