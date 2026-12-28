"""python -m scripts.istano_plates [--reload]"""
import sys
import numpy as np
from core.architecture import istano
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ijuk='384052',fibre='465266',charcoal='303546',crest='a04a23',
                  tip='ffbd33',lacquer='a5291b',fan='b54b23',leaf='57b1a2',gilt='ffc44d',
                  screen='d79046',fork='a24e29',drive='ffbd38',bearer='428d90',
                  rib='c98f58',pillar='8b341f',tie='cc6633',collar='af241b')
    path = OUT/'istano.glb'
    if '--reload' not in sys.argv:
        export(path,istano.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.28,-1],[0,16,-5],76,None),
             ('interior',[.48,.32,-1],[0,10,3],21,(2,-3)),
             ('section',[-1,0,0],[0,18,0],41,(0,25.5)),
             ('joinery',[.57,.54,-1],[2,5.34,-8],2.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            keep = (abs(x-2)<1)&np.isin(roles,['fork','drive','bearer'])
            tri[keep&(roles=='drive'),:,1] += .61
            tri[keep&(roles=='bearer'),:,2] += .44
            return keep
        if i==2:
            return (tri[:,:,2].min(1)>-11)&(x<27.5)
        return np.ones(len(tri),bool)
    compare('istano',tri,rgb,views,filters)


if __name__=='__main__':
    main()
