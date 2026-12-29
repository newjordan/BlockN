"""python -m scripts.aizu_byakkotai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aizu_byakkotai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(way="a45324",arm="14a996",pin="ffb522",paper="fff1ce",ink="171828",
                  yumi="ffa330",grip="c31e1e",string="fffcee",gold="ffbc1c",rail="cd291b",pillar="ab291b")
    path = OUT/"aizu_byakkotai.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.28,.41,-1],[0,12,-18],176,None),
             ("interior",[.29,.42,-1],[0,2.8,3],22,(2,-4)),
             ("section",[1,0,0],[0,19,0],44,None),
             ("joinery",[.68,.46,-1],[.8,2.45,4.8],5.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(y<5.18)&~np.isin(roles,["tie","kawara","brace"])
        if i==2:
            return (x<1)&(x>-6.2)&(z>-10)
        if i==3:
            keep = (abs(x-.8)<.58)&(y<5.01)&np.isin(roles,["way","arm","pin"])
            tri[keep&(roles=="arm"),:,2] -= .65
            tri[keep&(roles=="pin"),:,0] += 1.36
            rgb[keep] *= 1.32
            return keep
        return np.ones(len(x),bool)
    compare("aizu_byakkotai",tri,rgb,views,filters)


if __name__=='__main__':
    main()
