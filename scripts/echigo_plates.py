"""python -m scripts.echigo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echigo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow="e6eff8",kawara="526781",gable="f6dfa6",indigo="27519b",silk="ffe7a2",head="24a098",stile="cd7136",wedge="ffbf23",rail="da3424",bridge="d59856",jack="cf4736",king="dd943a")
    path = OUT/"echigo.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.45,.47,-1],[0,11,0],119,None),
             ("interior",[.43,.45,-1],[0,3,5],17,(2,1)),
             ("section",[0,0,-1],[0,16,0],39,(2,0)),
             ("joinery",[.52,.46,-1],[3.88,2.57,4.18],1.24,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<10)&((y<5.4)|(roles=="pillar"))&(z<10)
        if i==2:
            return (abs(x)<12.5)&(z<5)
        if i==3:
            keep = np.isin(roles,["head","stile","wedge"])&(abs(x-3)<1.2)&(abs(z-4.18)<.11)&(y<4)
            tri[keep&(roles=="head"),:,1] += .32
            tri[keep&(roles=="wedge"),:,1] += .66
            return keep
        return np.ones(len(tri),bool)
    compare("echigo",tri,rgb,views,filters)


if __name__=='__main__':
    main()
