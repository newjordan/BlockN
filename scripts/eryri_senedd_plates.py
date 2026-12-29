"""python -m scripts.eryri_senedd_plates [--reload]"""
import sys
import numpy as np
from core.architecture.eryri_senedd import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hammer="d08a45",pendant="a44a21",tusk="ffcb49",red="ae2424",gold="efb445",
                  light="ffe7ab",silver="cad4d2",green="409485",blue="344662",slate="425777",
                  seat="c84b26",arch="bd703a",plinth="686165",principal="bf6732")
    name = "eryri_senedd"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.58,.68],[0,14,0],107,None),
             ('interior',[.22,.12,1],[0,22,0],32,(2,-8.5)),
             ('section',[0,0,1],[0,18,0],39,(2,0)),
             ('joinery',[.55,.48,1],[9,21.5,0],11,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z)<1)&(x>0)&np.isin(r,['pendant','hammer','tusk'])
            tri[keep&(r=='hammer')] += [1,0,2]
            for s in (-1,1):
                tri[keep&(r=='tusk')&((x-8.1)*s>0)] += [s*1.85,1.1,s*1.3]
            return keep
        if i==1:
            return (abs(z)<9.8)&~np.isin(r,["light","gold"])
        if i==2:
            return (abs(z)<1.9)|((abs(z)<10)&(np.ptp(tri[:,:,2],axis=1)>15))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
