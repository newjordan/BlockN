"""python -m scripts.ryounkaku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ryounkaku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(copper='31807c',jade='24515a',gold='ffba45',cedar='bb4628',glass='92c4cf',
                  sash='ffebbd',post='9a301b',belt='cc6d37',butterfly='ffce36',finial='ffc42c')
    path = OUT/'ryounkaku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.27,-1],[0,30,0],68,None),
             ('interior',[.42,.59,-1],[0,6,0],15,(2,-2)),
             ('section',[0,0,-1],[0,30,0],67,None),
             ('joinery',[1,1.35,.55],[3.73,4.5,9],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<12)&~np.isin(roles,['copper','jade'])
        if i==2:
            keep = tri[:,:,2].max(1)>-.8
            tri[keep,:,2] = np.maximum(tri[keep,:,2],-.8)
            return keep
        if i==3:
            keep = (y<5)&(z>4)&(x>-4)&np.isin(roles,['belt','butterfly'])
            tri[keep&(roles=='butterfly')] += [0,1.25,0]
            return keep
        return np.ones(len(tri),bool)
    compare('ryounkaku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
