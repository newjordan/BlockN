"""python -m scripts.urnes_orm_plates [--reload]"""
import sys
import numpy as np
from core.architecture.urnes_orm import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sun="df9247",moon="ae4526",bolt="633523",tusk="13aea9",tar="393645",
                  slate="605667",blue="46495a",mast="7e391e",ochre="ed9843",wall="854023",
                  amber="ffca68",beast="ffc960",eye="291913",bronze="efac42",seat="c57b44",tie="aa5729")
    name = 'urnes_orm'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.89,.48,-1],[0,16,0],92,None),
             ('interior',[.9,.28,-1],[-4,10,-6],24,None),
             ('section',[0,0,-1],[0,20,0],45,None),
             ('joinery',[1,.38,-.71],[7,13.5,-3],4,None)]

    def filters(i):
        if i==3:
            mask = (x>5)&(abs(z+3)<3)&np.isin(r,['sun','moon','bolt','tusk'])
            for role,dx in [('sun',-.44),('moon',.44),('bolt',-1.3),('tusk',1.12)]:
                tri[r==role,:,0] += dx
            tri[r=="bolt",:,1] += 1.15
            return mask
        if i==2:
            return ((z>=0)&(z<6.5)) | np.isin(r,["sill","plate"])
        if i==1:
            return (z>-17)&(z<13)&(x<5)&(x>-13)&(y<17.6)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
