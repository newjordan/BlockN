"""python -m scripts.funadono_plates [--reload]"""
import sys
import numpy as np
from core.architecture.funadono import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(drive="ffbb33",bed="ba3922",guide="238b85",pillar="ae281d",hashira="c23321",
                  coil="eec477",line="eec477",gold="ffcd47",canvas="fff3cd",strake="c67d42",
                  wale="312723",rail="ce3724",screen="ebc490",court="2a626c",king="bf4629")
    path = OUT/"funadono.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.62,.43,-1],[0,13,0],79,None),
             ("interior",[.69,.65,-1],[0,7,0],43,None),
             ("section",[-1,0,0],[0,14,0],66,(0,0)),
             ("joinery",[.69,.6,-1],[0,1.67,0],2.35,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x<10)&(y<19)&~np.isin(roles,["kawara","taruki","fascia"])
        if i==3:
            tri[roles=="drive",:,1] += .33
            tri[roles=="guide",:,2] += np.sign(z[roles=="guide",None])*.23
            return (abs(z)<.3)&(np.isin(roles,["drive","bed","guide"]))
        return np.ones(len(tri),bool)
    compare('funadono',tri,rgb,views,filters)


if __name__=='__main__':
    main()
