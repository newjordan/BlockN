"""python -m scripts.nagasaki_ryu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki_ryu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='129987',amber='ffb42a',red='ef3926',gilt='ffda56',pupil='161927',
                  cup='c66b32',lip='fdb457',band='1c8c86',ball='dc3819',neck='974720',hashira='be3421')
    path = OUT/'nagasaki_ryu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.55,-1],[0,11,0],150,None),
             ('interior',[.76,.31,-1],[0,11,-31],25,None),
             ('section',[0,0,-1],[0,16,0],70,None),
             ('joinery',[1,.65,.52],[0,13.45,0],5.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z<-18)&(y<22)&((x<5)|(z>-27))
        if i==2:
            return (abs(z)<2.1)&(abs(x)<33)
        if i==3:
            keep = (abs(x)<3)&(abs(z)<1.2)&np.isin(roles,['cup','lip','band','ball','neck'])
            tri[keep&(roles=='band')] += [0,0,-2.25]
            tri[keep&(roles=='cup')] += [0,0,-.93]
            tri[keep&(roles=='lip')] += [0,0,1.62]
            return keep
        return np.ones(len(tri),bool)
    compare('nagasaki_ryu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
