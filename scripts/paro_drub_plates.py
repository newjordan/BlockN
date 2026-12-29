"""python -m scripts.paro_drub_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paro_drub import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='983e23',step='c67234',reach='df9948',blade='1ab9b9',jade='187673',
                  gold='ffbc37',red='b12c21',rock='726469',slate='605862',post='9c3016',
                  verdigris='205c61',copper='39777b',gilt='e09129')
    name = 'paro_drub'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.32,-1],[0,20,6],151,None),
             ('interior',[.44,.65,-1],[0,36,14],21,(2,11.8)),
             ('section',[-1,0,0],[0,48,13],42,(0,0)),
             ('joinery',[1,.45,-.58],[0,34.6,13],10.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='blade'] += [0,2,0]
            tri[r=='reach'] += [0,.48,0]
            tri[r=='heel'] -= [0,.48,0]
            return (abs(x)<.31)&(y>33.5)&(y<35)&np.isin(r,['heel','step','reach','blade'])
        if i==2:
            return abs(x)<10.5
        if i==1:
            return (abs(x)<9)&(y>=35)&(y<38.8)&~((r=="plaster")&(z<12))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
