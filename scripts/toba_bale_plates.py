"""python -m scripts.toba_bale_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toba_bale import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='9e4422',saddle='ec952f',drift='ffce26',red='c42e18',ivory='fff1c6',
                  palm='493939',char='211e29',reed='67514a',mat='dfb560',cushion='ad251b',
                  deck='c58347',wall='803c26',lake='31868b',rib='dc8833',walk='985333')
    name = 'toba_bale'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.36,.38,-1],[0,18,4],161,None),
             ('interior',[.24,.34,-1],[0,14,20],46,(2,6)),
             ('section',[-1,0,0],[0,21,12],99,(0,0)),
             ('joinery',[.72,.55,-1],[0,27,12],11,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='saddle',:,1] += 2.3
            for s in (-1,1):
                tri[(r=='drift')&((z-12)*s>0),:,0] += s*3.2
            return (abs(z-12)<1)&(abs(x)<2)&np.isin(r,['fork','saddle','drift'])
        if i==1:
            return (abs(x)<17)&(z<37)&(y<26)&~np.isin(r,['palm','char','reed','rib'])
        if i==2:
            return abs(x)<17
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
