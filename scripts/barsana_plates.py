"""python -m scripts.barsana_plates [--reload]"""
import sys
import numpy as np
from core.architecture.barsana import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(oak='865032',tail='d08c46',socket='984323',post='693426',tie='a96030',
                  ash='69564d',bark='543b32',slate='39404b',gold='ffcb44',grille='ffc457')
    path = OUT/"barsana.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.42,-1],[0,18,-9],73,None),
             ('interior',[.49,.64,-1],[0,3,-5],19,None),
             ('section',[1,.04,-.04],[0,26,-6],60,(0,0)),
             ('joinery',[1,1,.66],[3.86,.55,7.94],3,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<6)&(y<6.2)&~np.isin(roles,['spar','tie','ash','bark'])&(z>-14)&((x<3.6)|(y<1.5))
        if i==2:
            return (abs(x)<7)
        if i==3:
            keep = (y<.6)&(x>-3)&np.isin(roles,['tail','socket'])
            tri[keep&(roles=='tail')] += [0,.85,0]
            return keep
        return np.ones(len(tri),bool)
    compare("barsana",tri,rgb,views,filters)


if __name__=='__main__':
    main()
