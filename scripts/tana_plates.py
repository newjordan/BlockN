"""python -m scripts.tana_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tana import K, members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(straw='dbac60',reed='c79651',honey='edc177',blue='226688',gold='ffc344',
                  ochre='b63e23',heel='ad5025',toe='edad60',drift='19867c',post='873922')
    path = OUT/'tana.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.34,-1],[0,10,0],54,None),
             ('interior',[.28,.17,-1],[0,6,-6],21,(2,-11)),
             ('section',[0,0,-1],[0,13,0],53,(2,0)),
             ('joinery',[.48,.45,-1],[0,6.4,-19],6.7,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            keep = (abs(x)<=-K*z+1e-5)&(abs(z+19)<.4)&np.isin(roles,['heel','toe','drift','post','capital','gold'])
            tri[keep&(roles=='toe')] += [0,.85,0]
            tri[keep&(roles=='drift')] += [0,2.1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('tana',tri,rgb,views,filters)


if __name__=='__main__':
    main()
