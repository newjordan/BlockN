"""python -m scripts.uji_hatsu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uji_hatsu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='268091',foam='97e7eb',rail='e34423',pillar='c23b24',hashira='b5381b',
                  noren='347955',crest='ffd75a',cedar='cc773b',band='542723',matcha='94bf39',
                  heel='ea9b52',toe='b75b22',butterfly='ffcc24',makito='df4d21')
    path = OUT/'uji_hatsu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.105,.92,-1],[0,14,0],89,None),
             ('interior',[.35,.55,-1],[18,5,-24],23,(2,-30)),
             ('section',[0,0,-1],[0,16,0],68,(2,-1.6)),
             ('joinery',[.55,.49,-1],[13,7, -1.6],6.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-18)<13)&(abs(z+24)<10)&(y<10)
        if i==2:
            return abs(z)<10
        if i==3:
            keep = (abs(x-13)<3.1)&(abs(z+1.6)<.5)&np.isin(roles,['track','heel','toe','butterfly'])
            tri[keep&(roles=='toe')] += [.45,.45,0]
            tri[keep&(roles=='heel')] += [-.45,.45,0]
            tri[keep&(roles=='butterfly')] += [0,1.85,-.65]
            return keep
        return np.ones(len(tri),bool)
    compare('uji_hatsu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
