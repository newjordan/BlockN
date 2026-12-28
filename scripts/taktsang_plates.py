"""python -m scripts.taktsang_plates [--reload]"""
import sys
import numpy as np
from core.architecture import taktsang
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbd39',vermilion='a32918',jade='39a595',shake='465c68',
                  heel='944328',middle='cb7334',nose='a32a18',pin="ffd357",sword="24cab8",root="8b381a",step="da8533",arm="b14a24",reach="eca54b",crag="656261",rail="ab291f",copper="d25621")
    path = OUT/'taktsang.glb'
    if '--reload' not in sys.argv:
        export(path,taktsang.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.53,.36,-1],[0,16,19],131,None),
             ('interior',[.38,.32,-1],[0,18,17],16,(2,11)),
             ('section',[-1,0,0],[26,35,20],41,(0,26)),
             ('joinery',[1,.55,-.44],[0,14.6,9.3],9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9)&(y<20.4)&(y>=16)&(z<23)
        if i==2:
            return (x<35)&(z<29)&(roles!='crag')
        if i==3:
            keep = (abs(x)<.4)&np.isin(roles,['root','step','arm','reach','sword'])
            for role,d in [('root',-.9),('step',-.5),('reach',.5),('sword',1.6)]:
                tri[keep&(roles==role),:,1] += d
            return keep
        return np.ones(len(tri),bool)
    compare('taktsang',tri,rgb,views,filters)


if __name__=='__main__':
    main()
