"""python -m scripts.ripolles_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ripolles import members, chain
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbd32',ruby='b02b1b',cream='fff1ce',azure='2097aa',screen='438792',
                  slate='354158',blue='426383',pine='54687a',arch='d38e46',deck='d7b589',
                  heel='af5027',nose='e1a451',elm='ffde65',bench='953622',drop='ffbe44')
    path = OUT/'ripolles.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    h = chain(2.65,.16)
    views = [('exterior',[.53,.63,-1],[0,11,0],124,None),
             ('interior',[.18,.24,-1],[8,17,10],48,(2,0)),
             ('section',[0,0,-1],[0,17,0],102,(2,-.15)),
             ('joinery',[.45,.6,-1],[8,h+.5,0],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-8)<24)&(z<31)&~np.isin(roles,['pine','slate','blue'])
        if i==2:
            return (z<1)|(roles=="deck")
        if i==3:
            keep = (abs(x-8)<2.1)&(abs(z)<1)&np.isin(roles,['heel','nose','elm'])
            tri[keep&(roles=='nose')] += [.5,1,0]
            tri[keep&(roles=='elm')] -= [0,0,1.2]
            return keep
        return np.ones(len(tri),bool)
    compare('ripolles',tri,rgb,views,filters)


if __name__=='__main__':
    main()
