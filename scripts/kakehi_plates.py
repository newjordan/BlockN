"""python -m scripts.kakehi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kakehi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(water="439fa9",fall="95eded",lip="95eded",rice="acbd48",earth="735544",bank="918550",beam="d59151",brace="b86338",lining="dd944f",walk="edbc7f",cleat="98471c",rail="ffc568",screen="a95d31")
    path = OUT/'kakehi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[1,.74,.64],[0,7,76],158,None),
             ("interior",[.72,.9,1],[0,13,86],19,None),
             ("section",[0,0,-1],[0,12,40],10,(2,39.9)),
             ("joinery",[1,.4,-1],[1.4,13.5,40],1.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>74)&(z<96)&(roles!="water")
        if i==2:
            return abs(z-40)<3
        if i==3:
            return (abs(z-40)<1)&np.isin(roles,["hashira","kusabi","nuki","beam"])
        return np.ones(len(tri),bool)
    compare("kakehi",tri,rgb,views,filters)


if __name__=='__main__':
    main()
