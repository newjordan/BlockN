"""python -m scripts.akita_yuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akita_yuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lower="cf682a",upper="eaaa56",drift="b22114",hashira="aa2617",snow="d9edf9",seam="63809e",barge="b33216",akari="ffca5c",red="ef361b",ink="352624",bench="a94a26")
    path = OUT/"akita_yuki.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.68,-1],[0,10,0],134,None),
             ('interior',[.45,.24,-1],[0,11,42],31,(2,39)),
             ('section',[0,0,-1],[0,11,42],27,(2,42)),
             ('joinery',[.18,.74,-1],[0,22,42],3.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            return (abs(x)<11)&(z>25)&(z<59)&~np.isin(roles,['snow','seam'] if i==1 else [])
        if i==3:
            keep = (abs(tri[:,:,0]).max(1)<1)&(abs(tri[:,:,2]-42).max(1)<1)&np.isin(roles,['lower','upper','drift'])
            tri[keep&(roles=='upper')] += [0,.57,0]
            tri[keep&(roles=='drift')] -= [0,.94,0]
            return keep
        return np.ones(len(tri),bool)
    compare('akita_yuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
