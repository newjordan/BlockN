"""python -m scripts.kiso_boom_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_boom import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river="387c86",log="965528",endgrain="e2b678",lantern="ff5023",rail="d43a21",hashira="a42b1b",cheek="bb6935",butterfly="ffc134",washer="d96019",pintle="ffe19d",boom="e98624")
    path = OUT/'kiso_boom.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.28,.84,-1],[0,5,5],161,None),
             ("interior",[.32,.28,-1],[12,5,-10],12,None),
             ("section",[1,0,0],[12,5,7],64,(0,12)),
             ("joinery",[.49,1,-1],[8,.45,-17],3.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-12)<3.1)&(z>-14)&(z<5)&(y>1)&~np.isin(roles,["kawara","taruki","fascia","ridge","keta","fender"])
        if i==2:
            return ((abs(x-12)<3.1)|((roles=="keta")&(z>21)))&~np.isin(roles,["river","brace","boom","king"])
        if i==3:
            keep = (abs(x-8)<1)&np.isin(roles,["cheek","butterfly","pintle","washer"])
            for r,d in [("cheek",[0,0,.57]),("butterfly",[0,.65,0]),("washer",[0,1,0])]:
                k = keep&(roles==r)
                if r=="cheek":
                    # Keep the coplanar seam faces with their parent cheek.
                    for ids in np.split(np.flatnonzero(k),2):
                        tri[ids] += np.sign(z[ids].mean()+17)*np.array(d)
                else:
                    tri[k] += d
            return keep
        return np.ones(len(tri),bool)
    compare("kiso_boom",tri,rgb,views,filters)


if __name__=='__main__':
    main()
