"""python -m scripts.wakamatsu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.wakamatsu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jaw="b94920",axle="167c78",keeper="ffbc12",gilt="ffc348",hide="ffe5b5",
                  lacquer="9d231c",rail="e13315",spindle="ad351d",hashira="ac4121",hijiki="cf361c")
    path = OUT/'wakamatsu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.24,1],[0,19,0],49,None),
             ('interior',[.38,.82,1],[0,8,0],22,None),
             ('section',[0,0,1],[0,19,0],46,None),
             ('joinery',[.92,.64,1],[1.8,2,6.65],4.3,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,1].max(1)<9.6)&(tri[:,:,1].min(1)>-.5)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return (z<1)&(z>-8)
        if i==3:
            keep = (x>1)&(x<2.5)&(z>5)&(y<4)&np.isin(roles,['jaw','axle','keeper'])
            tri[keep&(roles=='keeper')] += [0,1.47,.3]
            tri[keep&(roles=='axle')] += [0,.95,0]
            return keep
        return np.ones(len(tri),bool)
    compare('wakamatsu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
