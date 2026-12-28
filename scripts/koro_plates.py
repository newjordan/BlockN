"""python -m scripts.koro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.koro import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(yoke="be4620",key="ffd336",link="e7aa47",bronze="35877c",ash="ded5ba",ember="ff3600",gold="ffc830",rail="d33615",hashira="b73616",arch="ac4923",keta="b93611")
    path = OUT/'koro.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.85,.49,-1],[0,2,-14],89,None),
             ("interior",[.42,.19,-1],[0,4,-6],13,None),
             ("section",[-1,0,0],[0,1,-18],69,(0,0)),
             ("joinery",[1,.45,-.71],[0,6.78,-7.23],2.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            omit = ["keta","clerestory","tie","kawara","taruki","fascia","lath","ridge"]
            return ((abs(x)<10)&(z<9)&(z>-10)& ~np.isin(roles,omit)) | (roles=="ishi")
        if i==3:
            keep = (abs(tri[:,:,0]).max(1)<=2.51)&(abs(z+7)<.6)&np.isin(roles,["yoke","link","key"])
            # Shorten the two exposed ends for the exploded detail only.
            mask = keep&(roles=="yoke")
            tri[mask,:,0] = np.clip(tri[mask,:,0],-.38,.38)
            tri[roles=="key",:,2] -= .85
            tri[(roles=="yoke")&(z<-7),:,2] -= .47
            return keep
        return np.ones(len(tri),bool)
    compare('koro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
