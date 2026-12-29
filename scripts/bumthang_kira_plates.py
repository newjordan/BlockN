"""python -m scripts.bumthang_kira_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bumthang_kira import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(madder='a62624',turquoise='129b98',saffron='ffb624',indigo='242147',
                  pine='a74622',jamb='873024',arm='da833b',tusk='ffd84a')
    name = 'bumthang_kira'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.42,.54,1],[0,17,-6],119,None),
             ('interior',[.6,.48,1],[0,1.4,22],21,None),
             ('section',[0,0,-1],[0,31,-37],55,(2,-37)),
             ('joinery',[1,.42,-.63],[3,7,31.55],7.1,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x-3)<1)&(z>28)&(y>4.49)&np.isin(r,['jamb','tusk','arm'])
            tri[keep&(r=='arm'),:,2] += 1.7
            tri[keep&(r=='tusk'),:,1] += 1.5
            tri[keep&(r=='tusk'),:,2] -= .85
            return keep
        if i==1:
            return (z>13)&(z<29)&(y<3.88)&((abs(x)<10)|(r=="board"))&(r!="ishi")
        if i==2:
            return z<-24
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
