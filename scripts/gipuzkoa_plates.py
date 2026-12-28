"""python -m scripts.gipuzkoa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gipuzkoa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clay='bf5030',rust='a23e22',ochre='dc6942',red='87251c',gold='ffc438',
                  spindle='ebae49',near='cd5527',far='26878a',beam='b96025',strap='78321b',
                  pomace='b5aa38',weight='797372',gableboard='fcebc7',rafter='e78a35')
    path = OUT/'gipuzkoa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.5,1],[0,12,0],157,None),
             ('interior',[.48,.5,1],[0,6,2],34,None),
             ('section',[0,0,1],[0,15,6],36,None),
             ('joinery',[.82,.55,1],[6,6,6],5.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x<9.4)&(x>-11)&(z<11)&(z>-12)&(y<14)
        if i==2:
            return (abs(x)<12)&(abs(z-6)<5)
        if i==3:
            keep = (abs(z-6)<3)&np.isin(roles,['spindle','near','far'])
            tri[keep&(roles=='near')] += [0,0,1.36]
            tri[keep&(roles=='far')] -= [0,0,1.36]
            return keep
        return np.ones(len(tri),bool)
    compare('gipuzkoa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
