"""python -m scripts.wieliczka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.wieliczka import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(crib='935632',cross='d49556',mast='973d24',shingle='316471',
                  fascia='bc7635',gilt='ffc536',rope='e7aa58',rim='9c3921',spoke='cb8040',
                  boss='b95c2e',arbor='267677',drift='ffb812',stave='643225',rail='edb659')
    path = OUT/'wieliczka.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.34,1],[0,22,0],70,None),
             ('interior',[.46,.55,1],[0,32,0],21,None),
             ('section',[0,0,1],[0,25,0],56,None),
             ('joinery',[.78,.71,1],[0,35.7,.5],6.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<8)&(y>21)&(y<39.35)&((z<3.5)|(y<30))&~np.isin(roles,["knee","fascia"])
        if i==2:
            return (abs(x)<11)&(z<.05)
        if i==3:
            keep = (abs(x)<5)&np.isin(roles,['arbor','drift','boss'])
            tri[keep&(roles=='drift')] += [0,1.38,0]
            return keep
        return np.ones(len(tri),bool)
    compare('wieliczka',tri,rgb,views,filters)


if __name__=='__main__':
    main()
