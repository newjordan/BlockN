"""python -m scripts.nyatapola_plates [--reload]"""
import sys
import numpy as np
from core.architecture import nyatapola
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold="ffc543",brick="a34f35",lotus="be4722",seat="8d4123",
                  shaft="d68a45",lock="ffce48",kawara="55484a",purlin="842c1f")
    path = OUT/'nyatapola.glb'
    if '--reload' not in sys.argv:
        export(path,nyatapola.members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.39,.4,-1],[0,18,-1],79,None),
             ("interior",[.45,.32,-1],[0,12.7,2],28,(2,-4)),
             ("section",[0,0,-1],[0,21,0],60,(2,0)),
             ("joinery",[1,.24,-1.25],[0,12.8,-12],5.25,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<10)&(y>9.8)&(y<15.81)&(z<9)&((roles!="board")|(y<11))
        if i==2:
            return z>0
        if i==3:
            keep = (abs(x)<.6)&(z<-10)&(y<15)&np.isin(roles,["shaft","seat","lock","lotus","gold"])
            tri[keep&~np.isin(roles,["seat","lock"]),:,1] += .8
            tri[keep&(roles=="lock"),:,0] += 1.2
            return keep
        return np.ones(len(tri),bool)
    compare('nyatapola',tri,rgb,views,filters)


if __name__=='__main__':
    main()
