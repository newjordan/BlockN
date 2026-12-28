"""python -m scripts.sapanta_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sapanta import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hill="789352",ash="566986",slate="43536b",smoke="617492",gold="ffca30",key="ff9923",bronze="e6aa4f",rail="ad4933",spindle="d19a66",post="a55d38",yoke="268f95")
    path = OUT/"sapanta.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.52,-1],[0,14,0],101,None),
             ('interior',[.3,.26,-1],[0,8.7,1],12,(2,0)),
             ('section',[0,0,-1],[0,23,0],52,(2,0)),
             ('joinery',[.85,.48,1],[0,5.45,6],2.65,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<8)&(z<8)&(y<11.4)&(y>5.7)&(roles!="drum")
        if i==2:
            return (abs(x)<10)&(z<10)
        if i==3:
            keep = np.isin(roles,['post','yoke','key'])&(abs(x)<.4)&(z>2)&(y<6)
            tri[keep&(roles=='key'),:,1] += .95
            return keep
        return np.ones(len(tri),bool)
    compare('sapanta',tri,rgb,views,filters)


if __name__=='__main__':
    main()
