"""python -m scripts.tongyeong_no_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tongyeong_no import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade="168370",azure="234679",gold="ffbf39",red="dd3926",ivory="fff0bf",
                  pillar="ae3224",abacus="be3821",drift="ffb530",lintel="185148",
                  core="a43922",girder="156868",sea="286678",rib="edb771",oak="894529",joist="be5522")
    name = "tongyeong_no"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [("exterior",[.39,.62,-1],[0,15,23],155,None),
             ("interior",[.48,.34,-1],[0,16,55],41,(2,42)),
             ("section",[1,0,0],[0,27,60],63,(0,0)),
             ("joinery",[.67,.82,-1],[0,15,40],4.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=="drift",:,1] += 1.37
            tri[r=="azure",:,1] += .56
            return np.isin(r,["jade","azure","abacus","drift"])& (abs(x)<2)& (abs(z-40)<2)& (abs(y-14.9)<.75)
        if i==1:
            return (z>41)&(z<79)&(y<25)&~np.isin(r,["kawara","ridge"])
        if i==2:
            return (z>36)&(abs(x)<24)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
