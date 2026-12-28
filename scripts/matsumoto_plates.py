"""python -m scripts.matsumoto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsumoto import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(char='38333a',soot='232433',red='ed4124',black='252329',
                  sleeperHook='b35928',downstand='efac5c',water='507782',walk='cc935a')
    path = OUT/'matsumoto.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.43,-1],[14,11,-6],80,None),
             ('interior',[-.58,.85,-1],[32,11,-15],26,None),
             ('section',[-1,0,0],[32,13,-8],38,(0,31.85)),
             ('joinery',[-1,.72,-.64],[24.3,10.7,-23.55],2.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>23)&(z<-3)&(y>10.59)&(y<15)&~np.isin(roles,['kawara','taruki','fascia','barge','gable'])
        if i==2:
            return (x>24)&(roles!='water')
        if i==3:
            tri[roles=='downstand',:,1] += .58
            return np.isin(roles,['sleeperHook','downstand'])&(x<38)&(z<-17)
        return np.ones(len(tri),bool)
    compare('matsumoto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
