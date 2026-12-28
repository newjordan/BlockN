"""python -m scripts.kanayama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanayama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rock='787267',column='b43b22',lacquer='433d39',paper='fff2d5',gilt='f6bf42',
                  rib='bb311e',crossrib='ad4121',boss='458574',wheel='c87c39',dog='ffe661',
                  tip='cc4127',axle='90512c',collar='525459',bearing='aa3924',washer='f3b547',
                  rail='dea465',rope='f7c77b',bin='bb3821',strap='353943',pier='ab5d32')
    path = OUT/'kanayama.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.53,-.58],[38,23,0],100,None),
             ('interior',[-1,-.42,-.22],[52,34,0],24,(0,48.6)),
             ('section',[0,0,-1],[34,24,5],78,(2,5)),
             ('joinery',[.8,.48,-.6],[7.3,8.1,-5.5],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(z)<17)&(tri[:,:,1].min(1)>27.19)&~np.isin(roles,['kawara','taruki','fascia','board','ridge'])
        if i==2:
            return (z<16)|(roles=='rock')
        if i==3:
            for r,shift in [('wheel',.33),('collar',.64),('dog',.99),('tip',.7)]:
                tri[roles==r,:,2] -= shift
            return (x<9)&((z<-4.99)|(roles=='axle'))&np.isin(roles,['axle','bearing','wheel','collar','dog','tip','washer'])
        return np.ones(len(tri),bool)
    compare('kanayama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
