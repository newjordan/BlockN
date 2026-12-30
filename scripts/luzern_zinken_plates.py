"""python -m scripts.luzern_zinken_plates [--reload]"""
import sys
import numpy as np
from core.architecture.luzern_zinken import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(azure='176aa0',red='b92120',gold='ffcc55',heart='aa4720',spruce='eb9440',
                  frontkey="ec3920",backkey='ffc016',deck='dfa871',pale='ce683d',kawara='465566',spandrel='99542c')
    path = OUT/'luzern_zinken.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1.28,.47,-1],[0,7,0],139,None),
             ('interior',[1,.24,-.38],(2,6,0),17,(2,-3)),
             ('section',[0,0,-1],[0,-6,0],64,(2,-.1)),
             ('joinery',[.78,.72,-1],[0,-.75,-4],7.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (tri[:,:,0].max(1)<28.1)&(tri[:,:,0].min(1)>-28.1)&((x<5.9)|(y<1.61))&(abs(z)<6)&(roles!='kawara')
        if i==2:
            return (abs(x)<30)&(abs(z)<5.6)
        if i==3:
            keep = (abs(x)<3)&(abs(z+4)<.8)&np.isin(roles,['spruce','heart','frontkey','backkey'])
            tri[keep&(roles=='spruce')] += [1.23,0,0]
            tri[keep&(roles=='heart')] -= [1.23,0,0]
            tri[keep&(roles=='frontkey')] -= [0,1.65,.36]
            tri[keep&(roles=='backkey')] += [0,1.65,.36]
            return keep
        return np.ones(len(tri),bool)
    compare('luzern_zinken',tri,rgb,views,filters)


if __name__=='__main__':
    main()
