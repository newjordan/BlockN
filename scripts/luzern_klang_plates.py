"""python -m scripts.luzern_klang_plates [--reload]"""
import sys
import numpy as np
from core.architecture.luzern_klang import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pond='497e98',gold='ffbb42',glass='eeeacf',lake='186275',pine='45978c',
                  shoe='a95524',cap='db923c',west='f5c674',east='c33523',peg='512c23',
                  rib='d28a43',pipe='e8d4ac',velvet='a22030',seat='dd7849')
    path = OUT/'luzern_klang.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.49,-1],[0,14,0],173,None),
             ('interior',[.24,.24,-1],[0,14,8],41,None),
             ('section',[0,0,-1],[0,17,0],42,None),
             ('joinery',[.48,.64,-1],[0,31.6,0],6.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<12.8)&(z>-6)&(y<29)&~np.isin(roles,["pond","joist"])&~((x<0)&np.isin(roles,["lake","pine","gold"]))
        if i==2:
            return (abs(x)<13)&(z>-.55)&(z<4.6)
        if i==3:
            keep = (abs(x)<2.1)&(abs(z)<.6)&np.isin(roles,['shoe','cap','peg','west','east'])
            for role,offset in [('shoe',[0,-1.2,0]),('cap',[0,1.2,0]),('peg',[0,.3,-1.6]),('west',[0,0,.65]),('east',[0,0,-.65])]:
                tri[keep&(roles==role)] += offset
            return keep
        return np.ones(len(x),bool)
    compare('luzern_klang',tri,rgb,views,filters)


if __name__=='__main__':
    main()
