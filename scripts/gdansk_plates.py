"""python -m scripts.gdansk_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gdansk import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(saddle="c87338",grain="eabd51",drift="ffb420",water="407588",
                  door="2f6466",sack="f7cd86",kawara="b84e31",boom="cb893f",rope="fbdc93")
    path = OUT/'gdansk.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.52,.38,-1],[0,15,-3],85,None),
             ("interior",[.51,.8,-1],[1,9,-7],24,None),
             ("section",[0,0,-1],[0,18,0],43,None),
             ("joinery",[.62,.56,-1],[7.5,3.3,-14],4.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9.5)&(z>-14.6)&(z<5)&(y<11)&(x<8.5)
        if i==2:
            return (abs(x)<10)&(abs(z)<4.7)
        if i==3:
            keep = (abs(x-7.5)<2.3)&(abs(z+14)<3)&(((y>2.16)&np.isin(roles,["saddle","return"]))|(roles=="drift"))&(y<2.7)
            tri[keep&(roles=="return"),:,1] += .48
            tri[keep&(roles=="drift"),:,1] += 3.24
            return keep
        return np.ones(len(tri),bool)
    compare("gdansk",tri,rgb,views,filters)


if __name__=='__main__':
    main()
