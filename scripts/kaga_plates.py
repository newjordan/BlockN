"""python -m scripts.kaga_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kaga import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='953922',lid='d88f45',draw='ae522b',glass='81c3cf',silk='ffe6ab',
                  cedar='ae6c3b',king='c24f2e',brace='bf803b',swift='cc7035',axle='392124')
    path = OUT/'kaga.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.63,.46,-1],[0,10,0],80,None),
             ('interior',[.42,.52,-1],[0,4,4],26,None),
             ('section',[0,0,-1],[0,11,0],54,None),
             ('joinery',[.6,.38,-1],[4,3,-2],2.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((z>-3)&(y<9.4)&(x<11))|np.isin(roles,["ishi","board","cedar"])
        if i==2:
            return (abs(z)<2.65)|np.isin(roles,['ishi','plate','ridge'])
        if i==3:
            keep = (abs(x-4)<1)&(abs(z+2)<.5)&np.isin(roles,['fork','lid','draw','kusabi'])
            tri[keep&(roles=='lid')] += [0,.9,0]
            tri[keep&(roles=='draw')] -= [.64,0,0]
            tri[keep&(roles=='kusabi')] += [.64,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kaga',tri,rgb,views,filters)


if __name__=='__main__':
    main()
