"""python -m scripts.hardanger_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hardanger import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rail="914b25",dog="148f93",neck="148f93",ear="148f93",heel="148f93",tusk="ffba27",shake="334454",slate="405866",mast="983923",barge="b33922",gold="fdb941",hull="cf5126",tar="472721",ridge="db8129",rib="de9546")
    path = OUT/'hardanger.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.52,.42,1],[0,11,-6],134,None),
             ("interior",[.62,.66,1],[0,5,0],23,None),
             ("section",[0,0,1],[0,13,0],51,None),
             ("joinery",[.75,.46,1],[1.5,.6,10],3.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<9)&(abs(z)<13)&(y<14)&(roles!="pile")
        if i==2:
            return (abs(x)<10)&(abs(z)<2)
        if i==3:
            keep = (abs(x-1.5)<1)&(abs(z-10)<1)&np.isin(roles,["rail","dog","neck","ear","heel","tusk"])
            tri[keep&(roles=="tusk"),:,0] += 1.05
            tri[keep&(roles!="rail"),:,1] += 1.32
            return keep
        return np.ones(len(tri),bool)
    compare("hardanger",tri,rgb,views,filters)


if __name__=='__main__':
    main()
