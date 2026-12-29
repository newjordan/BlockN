"""python -m scripts.stirling_royal_plates [--reload]"""
import sys
import numpy as np
from core.architecture.stirling_royal import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hammer='c47632',pendant='8b3321',peg='ffbc28',gilt='ffcb32',bow='bc773c',
                  ochre='f1b951',coping='ffdf8a',glass='497487',scarlet='d72319',floor='ba9068',
                  green='607857',slate='425063',blue='52637b',lead='647689',queen='a25625')
    path = OUT/'stirling_royal.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.51,.62,-1],[0,8,0],143,None),
             ('interior',[.21,.17,-1],[0,13,7],28,None),
             ('section',[0,0,-1],[0,12,0],27,None),
             ('joinery',[-.58,.47,-1],[6.45,10.8,0],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(z>=-.56)&((roles!='gilt')|(y<20))&(z<34)&~np.isin(roles,['blue','lead','slate','purlin','staff','scarlet'])
        if i==2:
            return (abs(x)<13)&(abs(z)<.52)&~np.isin(roles,['staff','scarlet'])
        if i==3:
            keep = (abs(z)<.56)&(x>0)&np.isin(roles,['hammer','pendant','peg','boss','gilt'])
            tri[keep&(roles=='hammer')] += [0,1.1,0]
            tri[keep&(roles=='peg')] -= [0,0,1.24]
            return keep
        return np.ones(len(x),bool)
    compare('stirling_royal',tri,rgb,views,filters)


if __name__=='__main__':
    main()
