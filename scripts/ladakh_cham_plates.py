"""python -m scripts.ladakh_cham_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ladakh_cham import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(poplar="bc3426",lotus="ee9c25",cloud="218883",wing="ab3422",drift="ffc63a",
                  snow="edfaff",ice="abc2cf",red="972526",gilt="ffbd33",tier="935238",bench="de8c41",plate="522625")
    name = "ladakh_cham"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [("exterior",[.32,.54,-1],[0,16,18],181,None),
             ("interior",[.72,.32,-1],[0,3,30],15,None),
             ("section",[-1,0,0],[0,24,62],81,None),
             ("joinery",[.62,.52,-1],[2,5,26],4.7,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,["poplar","lotus","cloud","wing","drift"])&(abs(x-2)<1.8)&(abs(z-26)<.7)&(y<6)
            for j,role in enumerate(("lotus","cloud","wing","drift")):
                tri[r==role,:,1] += min(j+1,3)*.44
            tri[r=="drift",:,2] -= 1.2
            return keep
        if i==1:
            return (abs(x)<9)&(z>24)&(z<35)&(y<5.41)&(r!="joist")
        if i==2:
            return (z>24)&(((x>=0)&(x<4))|np.isin(r,["plate","red","plaster"]))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
