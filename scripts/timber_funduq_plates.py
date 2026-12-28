"""python -m scripts.timber_funduq_plates [--reload]"""
import sys
import numpy as np
from core.architecture.timber_funduq import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lime="f4d4a0",jade="269685",tile="086053",gold="faa433",post="843f24",corbel="d77027",cotter="20a990",deck="bf7538",arch="b45328",sand="be9469")
    path = OUT/"timber_funduq.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.85,-1],[0,13,0],74,None),
             ('interior',[.32,.22,-1],[0,10,15],23,None),
             ('section',[1,0,0],[0,12,0],53,None),
             ('joinery',[1,.64,.55],[1.75,4,13.75],6.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>10)&(abs(x)<14)&(y<20.1)
        if i==2:
            return (abs(x)<3.4)&(roles!='sand')
        if i==3:
            keep = (abs(x-1.75)<1.76)&(z>12)&(z<17)&(y<5.01)&np.isin(roles,['post','corbel','cotter','plate','scroll'])
            tri[keep&(roles=='cotter')] += [0,1.28,0]
            tri[keep&(roles=='plate')] += [0,.68,0]
            tri[keep&(roles=='corbel')] += [0,0,-1.55]
            return keep
        return np.ones(len(tri),bool)
    compare('timber_funduq',tri,rgb,views,filters)


if __name__=='__main__':
    main()
