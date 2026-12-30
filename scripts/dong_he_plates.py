"""python -m scripts.dong_he_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dong_he import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='ae2417',gold='ffc655',fir='e58d40',cedar='9b4621',butterfly='ffbd0b',
                  hide='fff1cb',band='cc3319',deck='dc995d',kawara='394e61',rib='607786')
    path = OUT/'dong_he.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.18,.69,-1],[15,14,0],154,None),
             ('interior',[1,.3,-.48],[46,14,0],16,(2,-3.1)),
             ('section',[0,0,-1],[46,14,0],36,(2,-.1)),
             ('joinery',[.74,.65,-1],[22,3.72,0],16,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-46)<11)&(x<49)&(y<17.45)&(y>10.07)&(roles!="girder")
        if i==2:
            return abs(x-46)<20
        if i==3:
            keep = (abs(x-22)<6)&(((roles=="fir")&(y<4.93))|((roles=="cedar")&(y<4))|((roles=="butterfly")&(y<4.1)))
            tri[keep&(roles=='fir')] += [0,1.9,0]
            tri[keep&(roles=='cedar')] -= [0,1.9,0]
            tri[keep&(roles=='butterfly')] -= [0,0,1.4]
            return keep
        return np.ones(len(tri),bool)
    compare('dong_he',tri,rgb,views,filters)


if __name__=='__main__':
    main()
