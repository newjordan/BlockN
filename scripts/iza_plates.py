"""python -m scripts.iza_plates [--reload]"""
import sys
import numpy as np
from core.architecture.iza import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(felloe='247673',saddle='d85620',cotter='ffce37',scoop='c87732',
                  shake='39536a',aspen='617687',log='ac6337',gable='cc8247',bank='827862',
                  runner='b0a89c',flume='508ca5',spoke='dc934c',shaft='552a16')
    path = OUT/'iza.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.43,1],[-4,10,-7],91,None),
             ('interior',[.54,.65,1],[0,5,-7],24,None),
             ('section',[0,0,1],[0,10,0],27,None),
             ('joinery',[.63,.45,1],[0,10.95,1.4],3.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<10)&(z<-3.3)&(y<10)&~np.isin(roles,["shake","aspen","rafter"])&(x<7.8)
        if i==2:
            return (abs(x)<10)&(tri[:,:,2].max(1)>=-3.5)&(tri[:,:,2].min(1)<=1.7)
        if i==3:
            keep = (abs(tri[:,:,0]).max(1)<.61)&(y>9.5)&(z>.9)&np.isin(roles,['felloe','saddle','cotter'])
            tri[keep&(roles=='saddle')] += [0,.98,0]
            tri[keep&(roles=='cotter')] += [0,0,1]
            return keep
        return np.ones(len(tri),bool)
    compare('iza',tri,rgb,views,filters)


if __name__=='__main__':
    main()
