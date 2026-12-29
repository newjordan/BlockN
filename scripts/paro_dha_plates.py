"""python -m scripts.paro_dha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paro_dha import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='bd4222',reach='118884',prow='d47328',butterfly='ffc942',
                  snow='e6eff8',gold='ffc742',red='aa2b1c',jade='137d79',seat='db9554',
                  tile='586677',rust='93422b',slate='344255',mast='88371e',beam='d6582d')
    path = OUT/'paro_dha.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.76,-1],[0,15,12],148,None),
             ('interior',[-.75,.6,-1],[24,16,-6],32,(2,-14)),
             ('section',[0,0,-1],[24,16,-6],36,(2,-6.36)),
             ('joinery',[-.6,.42,-1],[24,4.8,-6],5.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>10)&(y<23)&(z<10)&(z>-17)
        if i==2:
            return (x>10)&(z<-3)&(z>-9)
        if i==3:
            keep = (x>20)&(abs(z+6)<1)&(y<6)&np.isin(roles,['heel','reach','prow','butterfly'])
            for role,dy in [('heel',-.75),('prow',.75)]:
                tri[keep&(roles==role)] += [0,dy,0]
            for s in (-1,1):
                tri[keep&(roles=='butterfly')&((x-24)*s>0)] += [0,0,-s*.85]
            return keep
        return np.ones(len(tri),bool)
    compare('paro_dha',tri,rgb,views,filters)


if __name__=='__main__':
    main()
