"""python -m scripts.irrawaddy_plates [--reload]"""
import sys
import numpy as np
from core.architecture.irrawaddy import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(inboard='9a4320',boom='168380',drift='ffb810',gilt='ffbf31',strake='952018',
                  kawara='278679',pillar='b12e12',screen='be2816',fascia='ef9b15',rail='d54521')
    path = OUT/'irrawaddy.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.56,1],[0,9,-7],81,None),
             ('interior',[.48,.74,1],[0,5,3],21,None),
             ('section',[0,0,1],[0,15,0],35,None),
             ('joinery',[.44,.73,1],[6.5,3.2,0],4.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<10)&(y<8.37)&(z<10)
        if i==2:
            return (abs(x)<10)&((roles=="plate")|(tri[:,:,2].min(1)<.31)&(tri[:,:,2].max(1)>-6))
        if i==3:
            keep = (x>0)&(x<10)&(abs(z)<1)&np.isin(roles,['inboard','boom','drift'])
            tri[keep&(roles=='boom')] += [0,.64,0]
            for s in (-1,1):
                tri[keep&(roles=='drift')&((x-6.5)*s>0)] += [.448*s,1.6,0]
            return keep
        return np.ones(len(tri),bool)
    compare('irrawaddy',tri,rgb,views,filters)


if __name__=='__main__':
    main()
