"""python -m scripts.noto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.noto import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth="b08c60",brine="49b8cc",walk="b69466",salt="fff7dc",fork="ce8147",lever="208d91",shaft="bb4530",key="ffcc32",pad="77706c",pillar="ac532c",spar="ca945c",tub="e69637")
    path = OUT/"noto.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.78,-1],[0,5,0],112,None),
             ('interior',[1,.3,-.48],[0,8,7],13,(0,0)),
             ('section',[1,0,0],[-4,8,0],27,(0,-4)),
             ('joinery',[1,.56,-.67],[-4,6.4,0],3.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>2)&(z<12)&(abs(x)<15)&(y<10.4)&~np.isin(roles,["lever","weight","kawara","spar","earth","walk"])
        if i==2:
            return (abs(z)<12)&((abs(x+4)<5)|np.isin(roles,["walk","earth"]))
        if i==3:
            keep = np.isin(roles,['fork','shaft','lever','key'])&(abs(x+4)<1)&(abs(z)<6)
            tri[keep&(roles=='key'),:,1] += .86
            return keep
        return np.ones(len(tri),bool)
    compare('noto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
