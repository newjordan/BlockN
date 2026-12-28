"""python -m scripts.bali_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bali import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pool='268e93',gold='ffbc35',pillar='bb3322',pendant='dd5422',
                  ijuk='292438',fibre='524043',thatch='373745',fork='cd5635',
                  tongue='f6ad60',pin='10bdae',ring='b13320',rib='d77739',rail='cd441b')
    path = OUT/'bali.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.59,-1],[0,5,30],144,None),
             ('interior',[.32,.19,-1],[0,7,1],30,(2,-3)),
             ('section',[0,0,-1],[0,7,0],32,(2,0)),
             ('joinery',[.52,.42,-1],[3,11.3,0],4.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i in (1,2):
            return (z<14)&(abs(x)<14)&((roles!='pool') if i==1 else True)
        if i==3:
            keep = np.isin(roles,['fork','tongue','pin'])&(abs(z)<.51)&(x>1.9)&(x<4.1)
            tri[keep&(roles=='pin'),:,2]-=.98
            tri[keep&(roles=='tongue')]+= [.45,-.45,-.36]
            tri[keep&(roles=='fork')]+= [-.45,.45,.52]
            return keep
        return np.ones(len(tri),bool)
    compare('bali',tri,rgb,views,filters)


if __name__=='__main__':
    main()
