"""python -m scripts.nanendo_plates [--reload]"""
import sys
import numpy as np
from core.architecture import nanendo
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hashira="b73820",nuki="c5562a",paper="ffedbe",rail="83291a",
                  gold="ffce43",hip="263951",barge="fff3db",hammer="cc6738",
                  table="c75b34",lip="e89341",spline="fada61",stock="ae663e",
                  knee="db9057",masu="ffecc1",hijiki="c63415",step="ada38d")
    path = OUT/'nanendo.glb'
    if '--reload' not in sys.argv:
        export(path,nanendo.members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.52,.39,-1],[0,8,-2],39,None),
             ("interior",[.34,.35,-1],[0,8,0],17,(2,-3)),
             ("section",[-1,0,0],[0,9,-3],39,(0,0)),
             ("joinery",[.64,.56,-1],[0,10.76,-7],2.5,None)]

    def filters(i):
        if i==3:
            selected = (np.isin(roles,["stock","lip","table","spline"]) 
                        & (abs(tri[:,:,2].mean(1)+7)<.4) & (abs(tri[:,:,0].mean(1))<3))
            upper = ((roles=="table") & (tri[:,:,1].mean(1)>10.74)) | (
                (roles=="lip") & (tri[:,:,1].mean(1)>10.74)) | (
                (roles=="stock") & (tri[:,:,0].mean(1)>0))
            tri[selected & upper,:,1] += .42
            tri[selected & (roles=="spline"),:,2] -= .32
            return selected
        if i==1:
            return ~np.isin(roles,["kawara","taruki","fascia","hip"])
        return np.ones(len(tri),bool)
    compare("nanendo",tri,rgb,views,filters)


if __name__=='__main__':
    main()
