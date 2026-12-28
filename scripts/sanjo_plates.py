"""python -m scripts.sanjo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sanjo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(weft='d67132',warp='196557',peg='ffcb36',slat='a15232',deck='d99256',
                  leaf='ffc552',pine='33634b',needle='427563',tatami='dcc58a',heri='254142',ishi='968878')
    path = OUT/'sanjo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.59,-1],[0,4,-10],107,None),
             ('interior',[.31,.11,-1],[0,3,-3],10,(2,-5)),
             ('section',[-1,0,0],[0,5,-17],65,(0,0)),
             ('joinery',[.85,.49,-1],[.25,4.6,-4.2],1.36,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            tri[roles=='weft',:,2] -= .16
            tri[roles=='peg',:,2] -= .37
            return np.isin(roles,['peg','weft','warp']) & (z<0) & (abs(tri[:,:,0]-.25).max(1)<.43) & (abs(tri[:,:,1]-4.6).max(1)<.43)
        return np.ones(len(tri),bool)
    compare('sanjo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
