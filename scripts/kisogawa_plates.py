"""python -m scripts.kisogawa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kisogawa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='246278',bank='79845b',boom='dea15b',pier='782f1c',pale='dfad66',
                  header='ae4726',rack='cd7638',fold='ffcf42',sole='1cb5aa',bed='572c23',
                  rail='c03822',masu='dc9f43',hijiki='b23c19',baluster='ce5427')
    path = OUT/'kisogawa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.65,-1],[0,7,1],121,None),
             ('interior',[.55,.42,-1],[0,9,0],21,None),
             ('section',[0,0,-1],[0,10,0],54,(2,0)),
             ('joinery',[.8,.45,-1],[4,8.15,0],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<8)&(abs(z)<5)&(y<17)&~((z<-2)&np.isin(roles,['rail','baluster','board']))
        if i==2:
            return (abs(z)<5)&(roles!='water')
        if i==3:
            tri[roles=='fold'] += [.55,.32,1.4]
            tri[roles=='sole'] -= [.55,.26,1.4]
            return np.isin(roles,['rack','fold','sole'])
        return np.ones(len(tri),bool)
    compare('kisogawa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
