"""python -m scripts.enden_plates [--reload]"""
import sys
import numpy as np
from core.architecture.enden import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(brine="429da4",sand="ceb887",beam="d59151",runner="c67942",brace="a55a32",cane="d4a961",bamboo="eec778",clay="ac593a",pan="343338",iron="535155",salt="ffffee",bark="42414a",cedar="625451",cheek="dc8c44",plug="ffcb7c")
    path = OUT/'enden.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.64,.66,1],[0,6,0],65,None),
             ("interior",[.58,.6,-1],[0,4,-3],26,None),
             ("section",[0,0,-1],[-17,6,0],16,(2,-.1)),
             ("joinery",[1,.5,-1],[20.2,11.45,0],1.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12)&(abs(z)<9)&(y<9)
        if i==2:
            return (x<-13)&(abs(z)<2)
        if i==3:
            return (abs(z)<1)&(x>18)&np.isin(roles,["hashira","kusabi","nuki","beam"])
        return np.ones(len(tri),bool)
    compare("enden",tri,rgb,views,filters)


if __name__=='__main__':
    main()
