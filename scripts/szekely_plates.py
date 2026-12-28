"""python -m scripts.szekely_plates [--reload]"""
import sys
import numpy as np
from core.architecture.szekely import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shake='475465',band='273746',sun='ffbc26',braid='ed9931',peg='ffc222',
                  oak='ab5028',beam='aa532a',knee='e29549',jamb='993d22',finial='ffbb28',deck='bc844c')
    path = OUT/'szekely.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.84,-1],[0,13,0],107,None),
             ('interior',[.52,.33,-1],[0,4.5,0],17,None),
             ('section',[-1,0,0],[0,24,0],52,(0,-.01)),
             ('joinery',[.41,.38,-1],[3.25,6.8,0],8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<5.1)&(abs(z)<5.1)&(y<9)&np.isin(roles,['ishi','jamb','beam','knee','peg','sun','braid'])
        if i==2:
            return (abs(x)<7)&(abs(z)<7)
        if i==3:
            keep = (abs(z)<1)&np.isin(roles,['knee','beam','jamb','peg'])
            tri[keep&(roles=='peg')] += [0,0,-3.1]
            tri[keep&(roles=='knee')] += [0,0,-1.6]
            return keep
        return np.ones(len(tri),bool)
    compare('szekely',tri,rgb,views,filters)


if __name__=='__main__':
    main()
