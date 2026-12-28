"""python -m scripts.kasama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kasama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clay="db8150",burnt="9d4226",earth="695348",pillar="a33e21",soot="583932",
                  wedge="ffbb21",spar="d3823c",saggar="f3ce88",tie="93462c",billet="dc9b54")
    path = OUT/'kasama.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[1,.46,-.68],[0,19,42],104,None),
             ("interior",[.66,.64,-1],[0,10,15],41,None),
             ("section",[0,.01,-1],[0,19,40],36,None),
             ("joinery",[-.55,.7,-1],[-10.5,11.6,0],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,2].min(1)>=7.45)&(tri[:,:,2].max(1)<=24.55)&~np.isin(roles,["kawara","rafter","ridge","purlin"])&~(np.isin(roles,["clay","burnt"])&(x>0)&(z<16))
        if i==2:
            # Shorten constant-section longitudinal stock along its pitch.
            long = np.isin(roles,["ridge","purlin"])
            dz = np.clip(tri[long,:,2],39.4,41)-tri[long,:,2]
            tri[long,:,2] += dz
            tri[long,:,1] += dz/4
            return (tri[:,:,2].max(1)>=39.4)&(tri[:,:,2].min(1)<=41)
        if i==3:
            keep = (z<1)&(x<0)&np.isin(roles,["tie","spar","wedge"])
            tri[keep&(roles=="wedge")] += [0,.25,-1.65]
            tri[keep&(roles=="spar")] += [0,1.2,0]
            return keep
        return np.ones(len(tri),bool)
    compare("kasama",tri,rgb,views,filters)


if __name__=='__main__':
    main()
