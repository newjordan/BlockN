"""python -m scripts.gondar_gibber_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gondar_gibber import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(king="ad4223",chord="99532b",drift="ffac29",gold="f2b432",red="98291b",
                  straw="be813d",rush="d39343",ochre="eba449",head="683123",column="882e18",ivory="fff2cb")
    name = 'gondar_gibber'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.79,.55,-1],[0,9,0],101,None),
             ('interior',[.42,.39,-1],[0,10,4],48,(2,-7)),
             ('section',[0,0,-1],[0,12,0],55,(2,-1)),
             ('joinery',[.6,.57,-1],[0,22,-.5],5.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='king',:,1] += 2.3
            tri[r=='drift',:,2] -= 2
            return np.isin(r,['king','drift','chord'])&(abs(z+.5)<1)
        if i==1:
            return ~np.isin(r,["straw","rush","screen","ochre","ishi"])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
