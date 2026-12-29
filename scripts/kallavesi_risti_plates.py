"""python -m scripts.kallavesi_risti_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kallavesi_risti import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(strut='218780',raker='d65c23',birch='ffe157',ash='ec9328',
                  ochre='e8a446',trim='fff1ca',pitch='253044',tar='313d4e',slate='405265',
                  pine='a34020',seat='d29048',back='ab5125',glass='376877',gold='ffba32')
    path = OUT/'kallavesi_risti.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.57,.46,-1],[0,22,0],76,None),
             ('interior',[.52,.45,-1],[0,8,2],35,(2,-7)),
             ('section',[0,0,-1],[0,28,0],70,(2,0)),
             ('joinery',[-.35,.42,1],[6.5,15.6,6.5],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (tri[:,:,1].min(1)<26)&~np.isin(roles,['pitch','tar','slate','drum','ridge'])
        if i==3:
            keep = (x>0)&(z>0)&np.isin(roles,['raker','strut','birch','ash'])
            for role,d in [('birch',.95),('ash',-.95)]:
                tri[keep&(roles==role)] += [-d,0,d]
            return keep
        return np.ones(len(tri),bool)
    compare('kallavesi_risti',tri,rgb,views,filters)


if __name__=='__main__':
    main()
