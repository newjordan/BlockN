"""python -m scripts.dolenjska_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dolenjska import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fir='40495a',larch='606575',barge='bd4624',lace='dfac64',gold='ffc345',
                  comb='99431e',rail='e9ad62',pin='ffcf33',knee='aa5728',king='d67c37')
    path = OUT/'dolenjska.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.47,-1],[0,13,16],94,None),
             ('interior',[.66,.55,-1],[0,7,2],28,(2,-7)),
             ('section',[0,0,-1],[0,16,0],37,(2,-3)),
             ('joinery',[1,.39,-.64],[6,2,-11.3],2.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            keep = (abs(x)<8)&(abs(z)<12.5)
            if i==1:
                keep &= (tri[:,:,1].max(1)<14.5)&~((x>5.5)&np.isin(roles,['comb','pin','rail']))
            return keep
        if i==3:
            keep = (x>5)&(z<-7)&np.isin(roles,['comb','rail','pin'])
            tri[keep&(roles=='pin')] += [.87,0,0]
            tri[keep&(roles=='rail')] += [0,0,1.2]
            return keep
        return np.ones(len(tri),bool)
    compare('dolenjska',tri,rgb,views,filters)


if __name__=='__main__':
    main()
