"""python -m scripts.toraja_rante_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toraja_rante import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mat="eab65c",saddle="db8932",runner="ae351b",drift="19d6bc",reed="b56529",straw="e2a552",
                  coal="221917",ivory="ffeac3",ochre="ffbb11",lacquer="b22114",horn="ffd595",
                  cap="432028",rafter="d59449",mast="bf532b",wall="db7835",tie="efae50")
    name = 'toraja_rante'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.45,.68,-1],[0,10,7],123,None),
             ('interior',[.55,.36,-1],[0,12,30],32,None),
             ('section',[-1,0,0],[0,18,30],46,None),
             ('joinery',[.69,.75,-1],[1.1,21,30],6,None)]
    def filters(i):
        if i==3:
            mask = (abs(x)<2)&(abs(z-30)<1)&np.isin(r,['saddle','runner','drift'])
            tri[r=='runner',:,1] += 1.3
            tri[r=='drift',:,0] += 2.45
            return mask
        if i==2:
            return (x>-.25)&(x<9.1)&(z>8)
        if i==1:
            return (abs(x)<10)&(z>19)&(x<4)&(y<21)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
