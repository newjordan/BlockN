"""python -m scripts.hirosaki_hana_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hirosaki_hana import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pond="548596",ruby="af2441",gold="ffbc34",silk="fff0d8",blush="ffb5bb",lamp="ff6441",hub="c67631",hook="f2ba74",key="ab2519",vein="953828")
    path = OUT/'hirosaki_hana.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.54,-1],[0,15,0],132,None),
             ('interior',[.34,.14,-1],[0,14,-17],34,None),
             ('section',[0,0,-1],[0,20,17],46,None),
             ('joinery',[.62,.65,-1],[2.5,27.1,-17],4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<16)&(z<-1)&(z>-22)
        if i==2:
            return (abs(x)<16)&(z>=16.6)
        if i==3:
            keep = (x>1)&(abs(z+17)<.6)&np.isin(roles,['hook','hub','key'])&(abs(np.arctan2(z+17,x))<.15708)
            tri[keep&(roles=='key')] += [0,0,-1.42]
            tri[keep&(roles=='hook')] += [0,1.17,0]
            return keep
        return np.ones(len(x),bool)
    compare('hirosaki_hana',tri,rgb,views,filters)


if __name__=='__main__':
    main()
