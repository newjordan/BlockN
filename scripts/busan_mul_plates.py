"""python -m scripts.busan_mul_plates [--reload]"""
import sys
import numpy as np
from core.architecture.busan_mul import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(arm="278074",rail="de5331",pin="ffbb31",pillar="ac3121",jade="26a17c",gold="ffbb3d",sea="458398",baluster="bc4226",seat="c76a31",bench="ffb960",crest="253441")
    name = 'busan_mul'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [("exterior",[.46,.53,-1],[0,10,0],118,None),
             ("interior",[.48,.24,-1],[0,11,3],23,None),
             ("section",[1,0,0],[0,12,0],27,None),
             ("joinery",[.6,.54,-1],[2,14.6,-6],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,["arm","rail","pin"])& (x>0)& (x<4)& (z<0)
            tri[r=="pin",:,1] += 1.3
            tri[r=="arm",:,1] -= .9
            return keep
        if i==1:
            return (z>=0)&(abs(x)<13)&(y>5.79)
        if i==2:
            return ((r=="nuki")|((x<=0)&(x>=-12)))&(y>0)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
