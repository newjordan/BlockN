"""python -m scripts.echizen_kami_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echizen_kami import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(paper="ffefc7",madder="e54e26",indigo="2485a2",gold="ffc143",
                  heel="bb5322",tooth="ed9634",drive="79331a",dog="25acac",guide="dfb164",
                  rail="cd4124",pillar="8f3223",kurin="ffc143",hoju="ffc143")
    path = OUT/"echizen_kami.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.37,.56,1],[0,15,-25],152,None),
             ("interior",[-.62,.48,1],[40,10,-5],27,None),
             ("section",[0,0,1],[0,27,0],150,None),
             ("joinery",[.32,.42,1],[.48,9.7,-29.32],3.1,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>10)&(x<60)&(z>-36)&(z<5)
        if i==2:
            return (abs(z)<5)|((roles=="ishi")&(abs(x)<11)&(abs(z)<11))
        if i==3:
            keep = np.isin(roles,["tooth","heel","drive","dog","guide","keeper","back"]) & (abs(z+32)<4) & (abs(x)<4)
            tri[keep] = tri[keep][:,:,[2,1,0]]*[-1,1,1]+[-32,0,-32]
            return keep
        return np.ones(len(tri),bool)
    compare("echizen_kami",tri,rgb,views,filters)


if __name__=='__main__':
    main()
