"""python -m scripts.nachi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nachi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffae27',post='bd3014',paper='ffecc6',plate='bd4e22',hijiki='cd4821',
                  pier='cc3416',arm='db8546',drift='ffd522',rail='ed3715',pool='267587',
                  masu='fca93d',cliff='445552',altar='c8421b',renji='71382a',jewel='faba34',
                  foam='e4ffff',fall='78cedc')
    path = OUT/'nachi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.38,.26,-1],[-4,13,0],65,None),
             ('interior',[-.44,.58,-1],[0,2,-2],23,None),
             ('section',[-1,0,0],[0,14,0],57,(0,-.2)),
             ('joinery',[-1,.55,.75],[0,-.45,-6],3.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,1].max(1)<=6.81)&(y>=-1.2)&(abs(x)<8)&~np.isin(roles,['ridge','plate','tie'])&(z<8)&~np.isin(roles,['ishi','cliff','fall','foam'])
        if i==2:
            return (x<9)&~((z<-11)&(y<0))&~np.isin(roles,['cliff','foam','fall'])
        if i==3:
            keep = (abs(x)<1)&(z<0)&(y<6)&np.isin(roles,['pier','arm','drift'])
            tri[keep&(roles=='drift')] += [-1.05,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('nachi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
