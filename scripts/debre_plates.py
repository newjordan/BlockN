"""python -m scripts.debre_plates [--reload]"""
import sys
import numpy as np
from core.architecture.debre import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(reed='b57839',straw='cf934d',daub='efe3c1',runner='582e23',head='cc6330',
                  cotter='fbc341',indigo='29547b',red='d02c1a',halo='ffca2e',ochre='df9053',
                  ivory='ffffdc',ink='24161a',mast='bc4830',tie='962b19',apron='a78662')
    path = OUT/'debre.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.57,.43,-1],[0,10,0],88,None),
             ('interior',[.35,-.82,-1],[0,12,0],20,None),
             ('section',[1,0,0],[0,14,0],42,None),
             ('joinery',[.68,.66,-1],[3,4.3,-12],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12)&(abs(z)<11)&(y<=15)&(roles!='apron')
        if i==2:
            return (tri[:,:,0].min(1)<=.2)&(tri[:,:,0].max(1)>-12)
        if i==3:
            keep = (abs(x-3)<1.51)&(abs(y-4.3)<.5)&np.isin(roles,['runner','head','cotter'])&(z<-10)
            tri[(roles=='runner')&(z<-12)] -= [0,0,.86]
            tri[roles=='cotter'] += [0,1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('debre',tri,rgb,views,filters)


if __name__=='__main__':
    main()
