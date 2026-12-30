"""python -m scripts.terengganu_awan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.terengganu_awan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water="467986",pile="59301d",post="983921",merbau="ec894a",shoe="bc4821",pin="13a9ac",
                  lace="ffc158",gold="ffce51",floor="d29253",walk="cc844e",amber="ffaa44",panel="91301f",
                  ash="475665",tar="253447",belian="334557",drop="f0ab41",curb="aa3420")
    name = "terengganu_awan"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'amber':[1,.45,.08]})
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.38,.64,-1],[0,10,0],142,None),
             ('interior',[.44,.24,-1],[0,10,7],36,None),
             ('section',[0,0,-1],[0,18,0],50,None),
             ('joinery',[.48,.74,-1],[9,6,-18],6.8,None)]

    def filters(i):
        if i==3:
            mask = (abs(x-9)<2.71)&(abs(z+18)<.52)&np.isin(r,['shoe','merbau','pin'])
            tri[r=='merbau',:,1] += 1.3
            tri[r=='pin',:,2] -= 1.1
            return mask
        if i==2:
            return (z>=0)&(z<22)&(abs(x)<22)&(r!='water')
        if i==1:
            return (z>=0)&(z<20)&(abs(x)<19)&(y<17)&(r!='water')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
