"""python -m scripts.asano_haku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.asano_haku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(leaf='ffcc34',red='c63816',capwood='e69442',foot='91401e',tusk='ffcb35',
                  cam='ffc441',shaft='552513',pin='492410',lever='cb7033',mallet='892721')
    path = OUT/'asano_haku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.67,-1],[0,7,0],149,None),
             ('interior',[.51,.56,-1],[0,3,-61],15,(2,-66)),
             ('section',[0,0,-1],[0,8,-56],20,(2,-57)),
             ('joinery',[.58,.37,-1],[0,3.45,-64.56],2.95,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            return (abs(x)<10)&(z<(-52 if i==1 else -54))&(y<(9 if i==1 else 20))&~np.isin(roles,["approach","ishi"])
        if i==3:
            keep = (z<-64.21)&(z>-65)&np.isin(roles,['foot','capwood','tusk','pin'])
            tri[keep&(roles=='tusk')] += [0,.88,0]
            tri[keep&(roles=='capwood')] += [0,.81,0]
            tri[keep&(roles=='pin')] += [0,0,-.84]
            return keep
        return np.ones(len(tri),bool)
    compare('asano_haku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
