"""python -m scripts.astigarraga_dolare_plates [--reload]"""
import sys
import numpy as np
from core.architecture.astigarraga_dolare import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ground="57745a",fork="b65024",lever="167b78",key="ffcb32",
                  kawara="b24226",glass="83cecb",iron="303b43",pomace="d98421",
                  stave="ae602a",brace="ce863b",mast="883d20")
    name = 'astigarraga_dolare'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.78,.46,-1],[0,12,0],107,None),
             ('interior',[-.41,.19,-1],[-6,5,7],22,None),
             ('section',[0,0,-1],[0,15,0],55,None),
             ('joinery',[.57,.44,-1],[-10,6.4,3],9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z-3)<2.1)&np.isin(r,['fork','key','lever'])
            tri[keep&(r=='key')&(y>6),:,2] -= 3.45
            tri[keep&(r=='key')&(y<6),:,2] += 3.45
            tri[keep&(r=='lever'),:,1] += 3.5
            return keep
        if i==1:
            return (z>.4)&(x>-14)&(r!='ground')
        if i==2:
            return (z>-.45)&(z<5.5)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
