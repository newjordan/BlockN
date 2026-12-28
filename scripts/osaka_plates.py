"""python -m scripts.osaka_plates [--reload]"""
import sys
import numpy as np
from core.architecture import osaka
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tablet='211c26',tiger='ffcb47',stripe='201720',lacquer='322d33',sill='e0a346',
                  renji='c48649',hashira='ab4523',barge='ffbd42',fascia='dcad53',
                  kawara='467775',cap='315655',cross='eca75a',bed='b24824',step='989183')
    path = OUT/'osaka.glb'
    if '--reload' not in sys.argv:
        export(path,osaka.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.28,-1],[0,21,0],88,None),
             ('interior',[-.36,.72,-1],[0,38,0],21,(2,-4.6)),
             ('section',[0,0,-1],[0,24,0],54,(2,0)),
             ('joinery',[.56,.63,-1],[-35.6,7,-14.6],6,None)]

    def filters(i):
        if i==3:
            tri[roles=='cross',:,1] += .84
            return np.isin(roles,['bed','cross'])
        if i==1:
            return (tri[:,:,1].min(1)<39.8)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return abs(tri[:,:,0].mean(1))<24
        return np.ones(len(tri),bool)
    compare('osaka',tri,rgb,views,filters)


if __name__=='__main__':
    main()
