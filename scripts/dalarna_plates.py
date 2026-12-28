"""python -m scripts.dalarna_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dalarna import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post="aa311e",pole="d54122",birch="226b40",vine="438743",bloom="ffbb32",
                  shingle="633c30",pine="925538",ridge="e29839",rail="ffffff",spindle="cf381d",
                  cap="cd401d",seat="cd7529",dog="139c91",journal="f5c774",arm="ffca43")
    file = OUT/'dalarna.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [("exterior",[.35,.85,-1],[0,10,0],174,None),
             ("interior",[-.72,.4,-1],[32,10,60],43,None),
             ("section",[1,0,0],[0,21,0],163,None),
             ("joinery",[1,.52,-.7],[1.12,3.45,0],3.65,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ((tri[:,:,0]>18)&(tri[:,:,0]<47)&(np.hypot(tri[:,:,0],tri[:,:,2])>61)&(tri[:,:,1]<20)).all(1)
        if i==2:
            return (tri[:,:,0].max(1)>-.7)&(tri[:,:,0].min(1)<.7)
        if i==3:
            keep = (x>.35)&(x<2)&(abs(z)<1)&np.isin(roles,["cap","seat","dog","journal"])
            tri[keep&(roles=="cap")] += [0,.89,0]
            tri[keep&(roles=="dog")] += [.7,.6,0]
            return keep
        return np.ones(len(tri),bool)
    compare("dalarna",tri,rgb,views,filters)


if __name__=='__main__':
    main()
