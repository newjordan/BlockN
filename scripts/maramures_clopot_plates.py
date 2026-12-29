"""python -m scripts.maramures_clopot_plates [--reload]"""
import sys
import numpy as np
from core.architecture.maramures_clopot import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(oak='ad5a2e',cross='edac60',dog='ffda44',hill='677954',gold='ffce54',
                  bronze='5d9990',blue='304252',slate='475866',ash='687981',red='a62e19')
    name = 'maramures_clopot'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.41,.42,1],[0,19,0],77,None),
             ('interior',[.52,.38,1],[0,20,0],20,None),
             ('section',[0,0,1],[0,25,0],55,(2,0)),
             ('joinery',[1,.84,.72],[4.05,6,4.05],3.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='cross'] += [0,.58,0]
            tri[r=='dog'] += [0,1.35,0]
            return (x>2)&(z>2)&(y>=5.2799)&(y<5.8801)&np.isin(r,['oak','cross','dog'])
        if i==1:
            return (abs(x)<8)&(abs(z)<8)&(y<23.28)&((z<5.7)|(y<17.631)&(r=="board"))
        if i==2:
            return (abs(z)<10)|np.isin(r,["hill","ishi","tread"])
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
