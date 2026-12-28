"""python -m scripts.nagahama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagahama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sleeve="a45428",slider="31a99c",bar="ffe038",gold="ffbe32",red="dc3021",paper="ffe6af",jade="168576",plum="743168",wheel="372129",apron="b7ad99")
    path = OUT/"nagahama.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.48,-1],[0,8,-4],76,None),
             ('interior',[.5,.38,-1],[0,7,0],17,None),
             ('section',[0,0,-1],[0,11,0],26,None),
             ('joinery',[1,.48,-1],[2.4,4.8,-2.4],7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x<5)&(x>-7.5)&(abs(z)<10)&(y<16)&~np.isin(roles,['renji','plaster','apron'])
        if i==2:
            return (abs(x)<10)&(tri[:,:,2].max(1)>-1)&(tri[:,:,2].min(1)<14)
        if i==3:
            keep = (x>1)&(x<4)&(abs(z+2.4)<1)&np.isin(roles,['slider','bar','sleeve'])
            tri[keep&(roles=='slider')] += [1.1,0,0]
            tri[keep&(roles=='bar')] += [-1.6,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('nagahama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
