"""python -m scripts.maramures_bells_plates [--reload]"""
import sys
import numpy as np
from core.architecture.maramures_bells import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='aa4023',caprail='169687',drift='ffbc18',bronze='d99734',
                  yoke='c88234',log='98512d',pier='603427',pale='deaa61',
                  rail='bb5221',gold='ffce38',ridge='566572',deck='bf884c')
    path = OUT/'maramures_bells.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.28,-1],[0,26,0],104,None),
             ('interior',[.47,.34,-1],[0,34,0],15,None),
             ('section',[0,0,-1],[0,30,0],96,None),
             ('joinery',[.42,.96,-1],[0,36.6,0],13,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            frame = np.isin(roles,['post','pier','pale','rail']) & (tri[:,:,2].min(1)>0.01)
            fittings = np.isin(roles,['heel','caprail','drift','yoke','stem','bronze','deck','joist'])
            return (abs(x)<8)&(abs(z)<8)&(frame|fittings)
        if i==2:
            return (tri[:,:,2].max(1)>0)&(tri[:,:,2].min(1)<3)
        if i==3:
            keep = (y>35)&np.isin(roles,['heel','caprail','drift'])
            tri[keep&(roles=='caprail')] += [0,1,0]
            tri[keep&(roles=='drift')] += [0,2.4,0]
            return keep
        return np.ones(len(tri),bool)
    compare('maramures_bells',tri,rgb,views,filters)


if __name__=='__main__':
    main()
