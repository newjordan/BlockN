"""python -m scripts.kangen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kangen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(jaw="b53616",butterfly="ffbd24",dolphin="356f70",cap="ffba32",
                  bird="ffb820",hull="482b24",sole="cb8650",walk="dfa565",ramp="d69345",
                  hashira="bf351a",rail="d44314",chime="e49923",gilt="ffc231",paper="fff3cd")
    path = OUT/'kangen.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.43,.51,-1],[0,6,-14],83,None),
             ("interior",[.24,.15,-1],[23,4,-27.5],15,(2,-33)),
             ("section",[0,0,-1],[0,12,0],48,(2,0)),
             ("joinery",[.65,1,-1],[31,1,-33.5],4.2,None)]

    def filters(i):
        if i==3:
            x,y,z = tri.mean(1).T
            keep = np.isin(roles,["jaw","butterfly","dolphin"]) & (x>29) & (z<-31)
            tri[roles=="butterfly",:,1] += .95
            jaws = roles=="jaw"
            a,b,c = tri[jaws].transpose(1,0,2)
            offset = z[jaws]+33.5
            seam = np.isclose(offset,0)
            offset[seam] = -np.cross(b-a,c-a)[seam,2]
            tri[jaws,:,2] += .35*np.sign(offset[:,None])
            return keep
        return np.ones(len(tri),bool)
    compare("kangen",tri,rgb,views,filters)


if __name__=='__main__':
    main()
