"""python -m scripts.sighet_carillon_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sighet_carillon import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tail='ae5631',socket='d08543',blue='233448',slate='425b70',snow='e3eef4',
                  bronze='318c80',lip='efb948',gold='ffbb38',yoke='c96629',strap='edb569',
                  wedge='ab2324',rail='a93722',picket='edb969',pier='643828',plinth='748395')
    path = OUT/'sighet_carillon.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.43,1],[0,28,20],96,None),
             ('interior',[.34,.25,-1],[0,35,0],14,(2,-1.6)),
             ('section',[0,0,-1],[0,33,0],74,(2,-1.6)),
             ('joinery',[.32,.42,1],[0,36.9,0],11,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<8)&(abs(z)<8)&(y>30.7)&(y<38.6)&~np.isin(roles,["snow","slate","blue","deck","tail","socket"])
        if i==2:
            return abs(z)<8
        if i==3:
            keep = (abs(x)<5)&(abs(z)<1)&np.isin(roles,['yoke','strap','wedge'])
            tri[keep&(roles=='strap'),:,1] += 1.6
            tri[keep&(roles=='wedge'),:,2] += 2
            return keep
        return np.ones(len(x),bool)
    compare('sighet_carillon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
