"""python -m scripts.luzern_bogen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.luzern_bogen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(azure='176aa0',red='b92120',gold='ffcc55',oak='aa4720',larch='eb9440',
                  drift='ffc016',deck='dfa871',pale='ce683d',kawara='465566',spandrel='99542c')
    path = OUT/'luzern_bogen.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1.28,.47,-1],[0,7,0],147,None),
             ('interior',[1,.24,-.38],(2,6,0),17,(2,-3)),
             ('section',[0,0,-1],[0,-4,0],44,(2,-.1)),
             ('joinery',[.44,.32,-1],[0,-.25,-4],3.1,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (tri[:,:,0].max(1)<20.1)&(tri[:,:,0].min(1)>-20.1)&((x<5.9)|(y<1.61))&(abs(z)<6)&(roles!='kawara')
        if i==2:
            return (abs(x)<22)&(abs(z)<5.6)
        if i==3:
            keep = (abs(x)<4.4)&(abs(z+4)<.7)&np.isin(roles,['oak','larch','drift'])
            tri[keep&(roles=='larch')] += [.55,0,0]
            tri[keep&(roles=='oak')] -= [.55,0,0]
            tri[keep&(roles=='drift')] -= [0,0,.66]
            return keep
        return np.ones(len(tri),bool)
    compare('luzern_bogen',tri,rgb,views,filters)


if __name__=='__main__':
    main()
