"""python -m scripts.kanda_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanda import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(indigo='344897',jade='139083',scarlet='d32419',mask='fff4da',iron='161827',
                  cheek='98441c',rocker='148079',pivot='ffb810',button='d52213',gilt='ffbe29',
                  silk='ffe4ac',rail='b32d19',rib='ffe698',ishi='aba49c',pillar='a83014')
    path = OUT/'kanda.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.46,1],[0,9,-3],58,None),
             ('interior',[.52,.76,1],[0,4,0],18,None),
             ('section',[0,0,1],[0,10.6,0],24,None),
             ('joinery',[.57,.65,1],[3,16.9,.25],5.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<7)&(y<10)&((z<2.2)|(y<3)|(roles=="felloe")|(roles=="iron")&(y<4.01)|(roles=="spoke"))
        if i==2:
            return (abs(x)<8)&(z<.25)
        if i==3:
            keep = (x>0)&(x<7)&np.isin(roles,['cheek','rocker','pivot','button'])
            tri[keep&(roles=='cheek')&(z>0)] += [0,0,.57]
            tri[keep&(roles=='cheek')&(z<0)] -= [0,0,.57]
            tri[keep&(roles=='pivot')] += [0,0,1.96]
            tri[keep&(roles=='button')] += [0,0,2.22]
            return keep
        return np.ones(len(tri),bool)
    compare('kanda',tri,rgb,views,filters)


if __name__=='__main__':
    main()
