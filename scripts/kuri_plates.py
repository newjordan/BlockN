"""python -m scripts.kuri_plates [--reload]"""
import sys
import numpy as np
from core.architecture import kuri
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(strap="c47939",pin="ffca48",shaft="964420",binding="eab859",iron="323842",ember="fa5521",clay="c68359",roll="607688",strut="a56035",brace="d99852",principal="af552c")
    path = OUT/"kuri.glb"
    if '--reload' not in sys.argv:
        export(path,kuri.members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.64,.48,-1],[0,10,0],54,None),
             ("interior",[.46,.38,-1],[0,4,3],13,(2,1)),
             ("section",[0,0,-1],[0,11,0],34,(2,2.6)),
             ("joinery",[.65,.48,-1],[0,7.4,2.85],2,None)]

    def filters(i):
        if i==3:
            tri[(roles=="strap") & (tri[:,:,2].mean(1)<3),:,2] -= .36
            tri[roles=="pin",:,2] -= .4
            return np.isin(roles,["strap","pin","shaft","binding","nuki"]) & (abs(tri[:,:,2].mean(1)-3)<1)
        if i==1:
            return tri[:,:,1].min(1)<8
        return np.ones(len(tri),bool)
    compare("kuri",tri,rgb,views,filters)


if __name__=='__main__':
    main()
