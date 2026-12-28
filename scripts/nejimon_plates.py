"""python -m scripts.nejimon_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nejimon import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(sea="38788c",quay="98826c",walk="dbad76",lead="efaa32",
                  nut="ac3617",follower="da5524",shaft="85502b",handbar="ffca42",
                  webbrace="ca581f",chord="aa2710",lattice="e1aa62",carrier="df9127")
    path = OUT/'nejimon.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.45,.54,-1],[0,9,2],145,None),
             ('interior',[.52,.34,-1],[41,19,3],45,(2,3)),
             ('section',[0,.06,-1],[0,7,0],49,(2,0)),
             ('joinery',[.42,.42,-1],[14,8.9,-4],6.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>23)&(y>2)
        if i==2:
            return (abs(x)<23)&(roles!='sea') | (roles=='quay')
        if i==3:
            mask = (x>12)&(x<16)&(z<-2)&np.isin(roles,['lead','nut','shaft','follower'])
            tri[mask & (roles=='nut')] += [1.8,0,0]
            tri[mask & (roles=='follower')] -= [1.8,0,0]
            return mask
        return np.ones(len(tri),bool)
    compare('nejimon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
