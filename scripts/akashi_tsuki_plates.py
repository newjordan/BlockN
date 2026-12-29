"""python -m scripts.akashi_tsuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akashi_tsuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='528492',night='17234b',star='fff2b4',gold='ffbf36',orbit='6585b8',
                  mat='b4ac64',curb='bd5424',heart='efa554',shoe='56a696',hashira='aa301d',bridge='e0b272')
    path = OUT/'akashi_tsuki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.24,.72,-1],[0,7,-20],154,None),
             ('interior',[.25,1,-1],[0,1,0],13,(2,-5.2)),
             ('section',[0,0,-1],[0,13,0],41,(2,0)),
             ('joinery',[.42,.54,-1],[2.55,.56,0],2.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (y<7)&(abs(z)<8)&(abs(x)<8)
        if i==2:
            return (abs(z)<5.6)&(abs(x)<8)
        if i==3:
            keep = (x>1.7)&(x<3)&(abs(np.arctan2(z,x))<.32725)&np.isin(roles,['heart','curb','shoe'])
            tri[keep&(roles=='curb'),:,0] += .55
            tri[keep&(roles=='shoe'),:,1] += .58
            return keep
        return np.ones(len(tri),bool)
    compare('akashi_tsuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
