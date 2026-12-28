"""python -m scripts.punakha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.punakha import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tail='c2854a',deadman='a3301b',drift='ffc146',river='438998',
                  post='aa4421',vermilion='ac291e',gold='fbb645',jade='188481',
                  shake='485569',blue='426078',slate='577893',rail='c33b23',girder='854127')
    path = OUT/'punakha.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.4,-.42],[0,5,0],123,None),
             ('interior',[-.48,.43,-1],[0,3,12],20,(2,5)),
             ('section',[-1,0,0],[0,5,0],108,(0,.15)),
             ('joinery',[-.55,.65,-1],[0,.2,37],3.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,['blue','slate','ridge','river','ishi'])&(z<29)&~((roles=='rafter')&(x<0))
        if i==2:
            return roles!='river'
        if i==3:
            top = tri[:,:,1].min(1)>=-.801
            keep = top&np.isin(roles,['tail','drift','deadman'])&(z>0)
            keep &= (roles=='deadman')|(abs(x)<.35)
            tri[keep&(roles=='deadman'),:,1] += .42
            tri[keep&(roles=='drift'),:,1] += 1.32
            return keep
        return np.ones(len(tri),bool)
    compare('punakha',tri,rgb,views,filters)


if __name__=='__main__':
    main()
