"""python -m scripts.suncheon_beom_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suncheon_beom import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(swallow='168a81',lotus='dc5225',drift='ffc942',bronze='467469',
                  gold='ffc742',red='aa2b1c',jade='137d79',desk='db9554',pine='99381c',
                  lattice='cb8649',beam='d6582d',pad='beb9af',tie='dd8237')
    path = OUT/'suncheon_beom.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.75,-1],[0,8,31],130,None),
             ('interior',[-.55,.42,-1],[0,5,-6],21,(2,-12)),
             ('section',[0,0,-1],[0,15,-6],36,(2,-6.3)),
             ('joinery',[.27,.65,-1],[8,10,-14],5.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (y<10)&(z<5)&(abs(x)<11)
        if i==2:
            return (z<7)&(abs(x)<13)
        if i==3:
            keep = (abs(x-8)<2)&(abs(z+14)<2)&np.isin(roles,['swallow','lotus','drift'])
            for role,dy in [('swallow',-.7),('lotus',.28),('drift',1.5)]:
                tri[keep&(roles==role)] += [0,dy,0]
            return keep
        return np.ones(len(tri),bool)
    compare('suncheon_beom',tri,rgb,views,filters)


if __name__=='__main__':
    main()
