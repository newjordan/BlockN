"""python -m scripts.iza_cruce_plates [--reload]"""
import sys
import numpy as np
from core.architecture.iza_cruce import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(oak='975126',bearer='d37c32',tusk='ffba12',silver='8b9baf',ash='637387',
                  slate='49596c',hill='62814d',wine='bc2724',blue='186486',gilt='ffbe37',
                  cedar='ac6341',log='894026',seat='cf844b',floor='daaa77',bronze='cc8721',
                  step='b19774',**{'return':'982821'})
    name = 'iza_cruce'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.45,.42,-1],[0,31,-4],134,None),
             ('interior',[.35,.87,-1],[0,13,13],40,(2,-2)),
             ('section',[1,0,0],[0,46,0],102,(0,0)),
             ('joinery',[.74,.72,-1],[0,52,-14],27,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            for role,dy in [('bearer',2),('return',5),('tusk',7)]:
                tri[r==role,:,1] += dy
            return (abs(x)<10)&np.isin(r,['oak','tusk','bearer','return'])
        if i==1:
            return (abs(x)<11)&(y<19)&~np.isin(r,["slate","ash","silver","gable"])&(y>7)&(z<30)
        if i==2:
            return abs(x)<14
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
