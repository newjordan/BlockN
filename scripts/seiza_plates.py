"""python -m scripts.seiza_plates [--reload]"""
import sys
import numpy as np
from core.architecture import seiza
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='717664',copper='428c83',track='e6ab54',domerib='b66228',mast='ce4323',
                  axis='453639',index='ffd457',orbit0='f07722',orbit1='4a90ae',orbit2='cb3723',
                  sun='ffbd22',journal='cd853e',cheekpost='ab4225',lockbar='ffbf31',column='ca4225')
    path = OUT/'seiza.glb'
    if '--reload' not in sys.argv:
        export(path,seiza.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.46,-1],[0,17,0],123,None),
             ('interior',[.58,.36,-1],[35,32,0],18,(2,-7)),
             ('section',[-1,.08,0],[35,24,0],43,(0,35)),
             ('joinery',[.74,.47,-1],[35,29.15,-5.1],3.35,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>21)&(y>25)&~np.isin(roles,['copper','domerib'])
        if i==2:
            return x>20
        if i==3:
            keep = (x>32)&(z<-4)&np.isin(roles,['lockbar','journal','pedestal','cheekpost'])
            tri[roles=='lockbar',:,0] += .96
            tri[roles=='cheekpost',:,0] += .32*np.sign(x[roles=='cheekpost',None]-35)
            return keep
        return np.ones(len(tri),bool)
    compare('seiza',tri,rgb,views,filters)


if __name__=='__main__':
    main()
