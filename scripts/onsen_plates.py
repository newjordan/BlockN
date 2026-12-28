"""python -m scripts.onsen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.onsen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(spring="49c9c3",hinoki="ffc378",paper="fff3bf",lattice="ab562a",bark="374552",cedar="536674",cheek="c27b42",saddle="ffb657",packer="b43614",louvre="df9951")
    path = OUT/'onsen.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.55,.54,1],[0,7,0],51,None),
             ("interior",[.6,1.6,1],[0,2,9],30,None),
             ("section",[0,0,-1],[0,8,0],28,(2,12.1)),
             ("joinery",[1,.5,-1],[6.65,4.35,8],1.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>0)&(y<6)&(abs(x)<9.6)
        if i==2:
            return (abs(z-12)<4.1)
        if i==3:
            return (abs(z-8)<4)&(x>5)&(x<8)&(y<6)
        return np.ones(len(tri),bool)
    compare("onsen",tri,rgb,views,filters)


if __name__=='__main__':
    main()
