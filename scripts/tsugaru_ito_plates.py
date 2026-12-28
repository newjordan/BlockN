"""python -m scripts.tsugaru_ito_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tsugaru_ito import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cedar="de9249",gold="ffd15a",screen="fff5da",vermilion="b82413",post="bc3721",
                  table="ce8434",koma="b93421",pin="12ad9a",ito="fffac1",back="943122",bench="eea654")
    file = OUT/'tsugaru_ito.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.52,.65,-1],[0,13,-10],180,None),
             ('interior',[.17,.29,-1],[0,14,10],66,None),
             ('section',[1,0,0],[0,19,-10],112,None),
             ('joinery',[.65,.62,-1],[0,3.9,-7],5.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-13)|(roles=="ishi")
        if i==2:
            return (x<=0)&(x>-43) | (roles=="ishi")&(y<0)
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['table','koma','pin'])
            tri[keep&(roles=='koma')] += [0,1,0]
            tri[keep&(roles=='pin')] += [1.25,.54,0]
            return keep
        return np.ones(len(tri),bool)
    compare('tsugaru_ito',tri,rgb,views,filters)


if __name__=='__main__':
    main()
