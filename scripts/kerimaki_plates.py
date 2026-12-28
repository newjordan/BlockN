"""python -m scripts.kerimaki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kerimaki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ochre="e7a644",white="ffefd2",copper="43857d",blue="426272",slate="354d62",
                  glass="25425b",gold="ffce44",shoe="ad5035",fork="efab54",bolt="813023",
                  pew="dca559",back="af6532",base="968879",gallery="d08f46")
    path = OUT/"kerimaki.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.68,.49,-1],[0,17,0],76,None),
             ("interior",[.32,.32,-1],[0,8,19],29,(2,10)),
             ("section",[.05,.08,-1],[0,21,0],70,(2,0)),
             ("joinery",[-1,.65,-.7],[0,25.25,-10],3.15,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((tri[:,:,1].max(1)<15.2)|((roles=="white")&(tri[:,:,1].max(1)<18)))&(abs(x)<10.3)&(z<30.3)
        if i==2:
            return (z<9.6)&(tri[:,:,2].max(1)>0)
        if i==3:
            keep = (abs(x)<1)&(z<-9)&np.isin(roles,["shoe","fork","bolt"])
            tri[keep&(roles=="fork")] += [0,1,0]
            tri[keep&(roles=="bolt")] += [-1.42,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare("kerimaki",tri,rgb,views,filters)


if __name__=='__main__':
    main()
