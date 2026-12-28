"""python -m scripts.wadokei_plates [--reload]"""
import sys
import numpy as np
from core.architecture.wadokei import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(dial='143d51',hour='ffcf62',sun='ff5d24',hand='ffe9ad',marker='b03618',
                  wheel='34586c',pin='efb850',pallet='ff5421',journal='af3919',lockbar='ffbd33',
                  cheekpost='d89047',weight='ab7029',drum='b6491d',gilt='ffbd33',spire='ffbd33')
    path = OUT/'wadokei.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.46,-1],[0,18,-6],112,None),
             ('interior',[.61,.38,-1],[0,36,-1],13,None),
             ('section',[-1,0,0],[0,28,0],57,(0,-1.5)),
             ('joinery',[.64,.48,-1],[0,36.5,-5],3.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<5)&((z>-4.95)|(roles=='arbor'))&(z<5)&(y>30)&(y<41.1)&(roles!='nuki')
        if i==2:
            return abs(x)<10
        if i==3:
            keep = (abs(z+5)<.32)&np.isin(roles,['journal','cheekpost','lockbar','pedestal'])
            tri[roles=='lockbar',:,1] += .65
            tri[roles=='journal',:,2] -= .75
            return keep
        return np.ones(len(tri),bool)
    compare('wadokei',tri,rgb,views,filters)


if __name__=='__main__':
    main()
