"""python -m scripts.punakha_dochey_plates [--reload]"""
import sys
import numpy as np
from core.architecture.punakha_dochey import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(white='fff6de',red='ac301d',vermilion='ad331e',court='ac9477',jade='24968c',
                  gold='ffbf38',ochre='ee8733',shadow='252237',slate='536175',jamb='962b17',
                  tusk='12bfbb',pine='ec9944',shelf='dd6d27',post='7e2417',rail='de7f33')
    name = 'punakha_dochey'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.46,.71,-1],[0,12,0],158,None),
             ('interior',[.65,.44,1],[14,9,-30],24,None),
             ('section',[0,0,-1],[0,21,0],66,None),
             ('joinery',[1,.45,.62],[11,7.2,-35.85],7.4,None)]

    def filters(i):
        if i==3:
            mask = (abs(x-11)<.5)&(y>=5)&(y<10)&(z<-32)&np.isin(r,['jamb','pine','tusk'])
            tri[r=='pine',:,2] -= 1.56
            tri[r=='tusk',:,2] += .97
            tri[r=='tusk',:,1] += .8
            return mask
        if i==2:
            return (z>=0)&(z<20)&(abs(x)<31)&(r!='court')
        if i==1:
            return (z<-24)&(x>2)&(x<26)&(y<14.36)&(r!='court')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
