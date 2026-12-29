"""python -m scripts.emmental_alp_plates [--reload]"""
import sys
import numpy as np
from core.architecture.emmental_alp import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='a05327',toe='ce8343',key='ffac29',bell='ffbd33',red='c32b22',
                  river='397c8c',cream='ffefce',umber='53251a',slate='374556',silver='566577')
    name = 'emmental_alp'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1.2,.48,-1],[0,-6,0],110,None),
             ('interior',[1,.45,-.48],[0,7,0],17,(2,-4)),
             ('section',[0,0,-1],[0,-5,0],111,(2,0)),
             ('joinery',[.45,1.25,-1],[4,-1.5,-4.5],9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='toe',:,1] += 2.1
            tri[(r=='key')&(x<4),:,2] -= 2.1
            tri[(r=='key')&(x>4),:,2] += 2.1
            return np.isin(r,['heel','toe','key'])&(abs(z+4.5)<1)&(abs(x-4)<4)
        if i==1:
            return ~np.isin(r,["rafter","king","slate","silver","strut"])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
