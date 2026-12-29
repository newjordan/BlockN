"""python -m scripts.lofoten_ting_plates [--reload]"""
import sys
import numpy as np
from core.architecture.lofoten_ting import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(keel='d87132',wale='33968f',trenail='ffca52',tar='283440',sea='375860',
                  pine='595042',pad='84817e',lath='c28853',post='653020',band='a33720',
                  seat='f3b564',bench='933c28',gold='ffbb35',hearth='575050',red='aa321e')
    path = OUT/'lofoten_ting.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.34,.28,-1],[0,10,0],47,None),
             ('interior',[.28,.34,-1],[0,10,5],44,(2,.01)),
             ('section',[0,0,-1],[0,12,0],46,(2,0)),
             ('joinery',[.35,.47,-1],[11,14.4,0],7.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ~np.isin(r,['lath','tar','pine','sea','spire'])
        if i==2:
            return z<4
        if i==3:
            keep = (abs(z)<.55)&(x>0)&np.isin(r,['keel','wale','trenail'])
            tri[r=='keel'] -= [0,0,.56]
            tri[r=='wale'] += [0,0,.56]
            tri[r=='trenail'] -= [0,0,1.75]
            return keep
        return np.ones(len(x),bool)
    compare('lofoten_ting',tri,rgb,views,filters)


if __name__=='__main__':
    main()
