"""python -m scripts.mara_turn_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mara_turn import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(socket='a34627',tail='fba743',pin='12ddce',gold='ffca42',clad='985435',
                  copper='539386',bronze='e8a542',lip='ffd766',lattice='ffc67b',oak='612519',
                  earth='57613e',red='bf321f',blue='236090',rail='a73316',rib='da8642')
    name = 'mara_turn'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[1,.39,-.72],[0,31,-7],91,None),
             ('interior',[.25,.52,-1],[0,6,10],23,None),
             ('section',[0,0,-1],[0,40,-21],23,(2,-21.4)),
             ('joinery',[.48,.82,-1],[0,28,-27.5],6,None)]

    def filters(i):
        if i==3:
            mask = (abs(x)<4.99)&(z<-25)&(abs(y-27.5)<1)&np.isin(r,['socket','tail','pin'])
            tri[r=='tail',:,2] -= 2
            tri[r=='pin',:,1] += 1.65
            return mask
        if i==2:
            return z<-12
        if i==1:
            return (z>0)&(y<13)&~np.isin(r,['kawara','slate'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
