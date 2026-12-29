"""python -m scripts.nidaros_pilegrim_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nidaros_pilegrim import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='15766b',leg='c74e25',pin='ffbf21',gold='edaa35',mast='844528',
                  shingle='315052',slate='436362',spire='274145',light='ffdf91',
                  gable='995535',screen='84492a',portal='cb823a',tie='985727')
    path = OUT/'nidaros_pilegrim.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.54,1],[0,22,0],221,None),
             ('interior',[.36,.21,1],[0,12,23],31,None),
             ('section',[0,0,1],[0,36,0],79,None),
             ('joinery',[.56,.28,1],[0,14,18],19,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9)&(z>9)&(z<31)&~np.isin(roles,['shingle','slate','screen'])
        if i==2:
            return (abs(x)<26)&(z<.1)&(z>-8.1)
        if i==3:
            keep = (abs(z-18)<1)&np.isin(roles,['fork','leg','pin'])
            for s in (-1,1):
                tri[keep&(roles=='leg')&(np.max(abs(tri[:,:,1]+s*tri[:,:,0]-16),axis=1)<.41)] += [0,2.7,-s*2.2]
                tri[keep&(roles=='pin')&(s*x>0)] += [0,0,-s*2]
            return keep
        return np.ones(len(x),bool)
    compare('nidaros_pilegrim',tri,rgb,views,filters)


if __name__=='__main__':
    main()
