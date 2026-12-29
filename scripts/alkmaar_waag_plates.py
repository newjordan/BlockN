"""python -m scripts.alkmaar_waag_plates [--reload]"""
import sys
import numpy as np
from core.architecture.alkmaar_waag import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lever="a55425",back="cf7626",knife="323e52",socket="bc4827",pan="de9450",gouda="ffbd22",edam="d52c1d",pantile="bc4727",clay="da6636",glass="215366",amber="ef9720",coping="fff3c6",frieze="dd4128",spire="30867c",quay="9c8978",principal="c88542")
    path = OUT/'alkmaar_waag.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.53,.69,1],[0,13,0],158,None),
             ("interior",[.52,.5,1],[0,7,16],28,None),
             ("section",[0,0,1],[0,18,0],40,None),
             ("joinery",[.68,.46,1],[0,10,16],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<12)&(z>7)&(z<23)&(y<15)&(roles!="hashira")
        if i==2:
            return (abs(x)<12)&(abs(z)<2.6)
        if i==3:
            keep = ((abs(x)<4)|(roles=="lever"))&(abs(z-16)<3)&np.isin(roles,["lever","socket","knife","back"])
            tri[keep&(roles=="socket"),:,1] -= .5
            tri[keep&(roles=="knife"),:,1] -= .18
            return keep
        return np.ones(len(x),bool)
    compare("alkmaar_waag",tri,rgb,views,filters)


if __name__=='__main__':
    main()
