"""python -m scripts.hardanger_klink_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hardanger_klink import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast="ce793e",hammer="d04422",draw="15cbb5",haunch="f6b557",leg="e49043",
                  rib="ce7839",pine="ebb965",tar="29384a",sea="405469",light="ffdd83",
                  gold="ffb533",red="a93121",stave="693528")
    name = "hardanger_klink"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'light':[1,.54,.12]})
    tri,rgb,r = reload(path)
    views = [('exterior',[-.68,.4,-1],[0,12,0],98,None),
             ('interior',[.24,.08,-1],[0,16,0],39,None),
             ('section',[0,0,-1],[0,17,0],51,(2,-1)),
             ('joinery',[.65,.7,-1],[11,13,0],8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            tri[r=="hammer",:,0] -= 2.1
            tri[r=="draw",:,2] -= 2
            tri[r=="haunch",:,1] -= .7
            return (abs(z)<1)&np.isin(r,["mast","hammer","haunch","leg","draw"])
        if i==2:
            return abs(z)<2
        if i==1:
            return (z>-1)&(z<20)&(r!="red")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
