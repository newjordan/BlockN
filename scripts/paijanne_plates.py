"""python -m scripts.paijanne_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paijanne import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc344',red='a33120',trim='fff1cd',lake='448496',glass='83b7c1',
                  tar='473532',pine='835036',slate='604236',copper='38796a',gable='a33120',
                  bearer='b3532b',upper='d5934c',mast='815134',pin='ffe27b',rib='eeac5b')
    path = OUT/'paijanne.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.68,.52,-1],[0,18,0],93,None),
             ('interior',[.16,.21,-1],[0,12,17],35,(2,2)),
             ('section',[0,0,-1],[0,24,0],89,(2,0)),
             ('joinery',[.8,.78,-1],[10,10.85,-10],4.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<11.5)&(y<28)&((roles!='rib')|(z>9.8))&~np.isin(roles,['tar','pine','slate'])
        if i==2:
            return (z<11)&(roles!='lake')
        if i==3:
            keep = (x>0)&(z<0)&np.isin(roles,['mast','pin','upper','bearer'])
            tri[keep&(roles=='upper')] += [0,1,0]
            tri[keep&(roles=='pin')] += [1.3,.49,0]
            tri[keep&(roles=='mast')] -= [0,1.35,0]
            return keep
        return np.ones(len(tri),bool)
    compare('paijanne',tri,rgb,views,filters)


if __name__=='__main__':
    main()
