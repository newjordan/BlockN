"""python -m scripts.iimori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.iimori import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel="943719",toe="ed972e",key="17b9af",rail="bd3018",gold="ffb433",renji="965736",hijiki="ce4419")
    path = OUT/'iimori.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.44,.27,-1],[0,25,0],58,None),
             ("interior",[.48,.59,-1],[0,16,-9],24,None),
             ("section",[1,.06,0],[0,25,0],58,None),
             ("joinery",[1,.78,-.56],[0,12,-12],8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<13)&(tri[:,:,1].min(1)>7)&(tri[:,:,1].max(1)<23)&(z<0)&~np.isin(roles,["plaster","renji","sill","kawara","cap","taruki","fascia","ring","hijiki"])
        if i==2:
            return abs(x)<3
        if i==3:
            keep = (abs(x)<.3)&(z<0)&(abs(y-11.97)<1)&np.isin(roles,["heel","toe","key"])
            tri[keep&(roles=="toe")] += [0,1.3,0]
            tri[keep&(roles=="key")] += [0,.65,0]
            return keep
        return np.ones(len(tri),bool)
    compare("iimori",tri,rgb,views,filters)


if __name__=='__main__':
    main()
