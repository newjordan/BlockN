"""python -m scripts.ambohimanga_kianja_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ambohimanga_kianja import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork="702f21",horn="cd5528",mate="893620",key="ffbd12",ivory="fff1ce",red="ae2825",straw="cf964b",reed="bc8042",ochre="ddaa65",earth="965841",path="d89362",gold="ffb526",mat="148585",keycloth="ffc127",cedar="ce7645")
    name = "ambohimanga_kianja"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.46,-1],[0,23,-2],123,None),
             ('interior',[.35,.88,-1],[0,31,16],31,(2,4)),
             ('section',[0,0,-1],[0,31,16],68,(2,16)),
             ('joinery',[.65,.45,-1],[0,58,0],16,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='horn',:,2] += 2
            tri[r=='mate',:,2] -= 2
            tri[r=='key',:,2] -= 7
            return (z<2)&(abs(x)<10)&(y>48)&np.isin(r,['fork','horn','mate','key'])
        if i==1:
            return (abs(x)<13)&(y<34.9)&(y>28)&(z<33)
        if i==2:
            return (abs(x)<15)&(z<36)
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
