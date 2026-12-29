"""python -m scripts.maramures_fair_plates [--reload]"""
import sys
import numpy as np
from core.architecture.maramures_fair import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lintel="c77d39",fork="913718",pin="ffbc22",gold="ffd554",
                  carving="f6af52",rail="a74723",kawara="445666",mast="db8e52")
    path = OUT/"maramures_fair.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.69,.46,-1],[0,22,0],140,None),
             ('interior',[1,.36,-.28],[-17,10,0],15,(0,-13)),
             ('section',[-1,0,0],[0,35,0],66,(0,0)),
             ('joinery',[.8,.55,-1],[-16,12,-3],4.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x+16)<10)&~np.isin(roles,['kawara','ridge','ishi'])
        if i==2:
            return (abs(x)<5.5)|((abs(tri[:,:,0]).max(1)<=6.001)&np.isin(roles,["board","ishi","floor"]))
        if i==3:
            keep = (abs(x+16)<1)&(z<0)&np.isin(roles,['pin','lintel','fork'])
            tri[keep&(roles=='lintel')] += [0,1.24,0]
            tri[keep&(roles=='pin')] += [1.33,.266,0]
            return keep
        return np.ones(len(tri),bool)
    compare('maramures_fair',tri,rgb,views,filters)


if __name__=='__main__':
    main()
