"""python -m scripts.imerina_valiha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.imerina_valiha import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rosewood="642539",ochre="ee8129",vermilion="c93923",drift="ffd133",
                  straw="e7aa53",honey="ffcd72",rust="a64725",ivory="fff1cb",
                  bamboo="ab5722",gold="ffda61",earth="be7850",tie="73371e")
    name = 'imerina_valiha'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.49,1.25,1],[0,7,0],133,None),
             ('interior',[.52,.5,1],[0,4,-35],29,None),
             ('section',[0,0,1],[0,13,-31],31,(2,-31)),
             ('joinery',[.87,.26,1],[0,22,-14.12],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (z>-14.68)&(z<-13)&(abs(x)<10)&np.isin(r,['rosewood','ochre','vermilion','drift'])
            tri[keep&(r=='rosewood'),:,2] -= .9
            tri[keep&(r=='vermilion'),:,2] += .9
            tri[keep&(r=='drift'),:,2] += 3.12
            return keep
        if i==1:
            return (z<-24)&(abs(x)<10)&(y<9.4)&~np.isin(r,['straw','rust','honey'])
        if i==2:
            return (abs(x)<10)&(z<-12)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
