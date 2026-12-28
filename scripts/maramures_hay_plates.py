"""python -m scripts.maramures_hay_plates [--reload]"""
import sys
import numpy as np
from core.architecture.maramures_hay import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(slate='434555',ash='68636b',gold='ffb63b',hay='eeb951',rope='804123',
                  sleeve='ac4823',bolt='ffb635',keeper='862709',mast='ce8851',fascia='ae3522',tooth='ffdc94')
    path = OUT/'maramures_hay.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.49,-1],[0,7,11],99,None),
             ('interior',[.32,.36,-1],[0,5,0],26,None),
             ('section',[-1,0,0],[0,11,0],34,(0,0)),
             ('joinery',[.82,.46,-1],[8.5,9.74,-8.5],4.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            keep = (abs(x)<9.1)&(abs(z)<9.1)
            if i==1:
                keep &= (y<13)&~np.isin(roles,['ash','slate','tooth','fascia'])
            return keep
        if i==3:
            keep = (x>7)&(x<10)&(z<-7)&np.isin(roles,['mast','sleeve','bolt','keeper'])
            for r,d in [('bolt',[0,0,-1.65]),('keeper',[.9,-.6,.55]),('sleeve',[0,.88,0])]:
                tri[keep&(roles==r)] += d
            return keep
        return np.ones(len(tri),bool)
    compare('maramures_hay',tri,rgb,views,filters)


if __name__=='__main__':
    main()
