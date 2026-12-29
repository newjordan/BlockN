"""python -m scripts.tana_debr_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tana_debr import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ring='a84b25',principal='efac60',drift='18dcc9',post='9e5428',gold='ffbe39',
                  ivory='fff1cb',blue='175089',red='c9311d',green='008475',reed='c18640',
                  honey='e8ad54',straw='d5994c',lantern='204e76',base='ae9472')
    name = 'tana_debr'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[-.48,.36,-1],[0,15,0],74,None),
             ('interior',[-.45,.54,-1],[0,6,-10],41,None),
             ('section',[0,0,-1],[0,15,0],74,None),
             ('joinery',[.56,.52,-1],[5.95,25.75,0],4.2,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = (abs(z)<.42)&(x>4)&np.isin(r,['ring','principal','drift'])
            tri[r=='principal',:,0] += .94
            tri[r=='drift',:,1] += 1.76
            return keep
        if i==1:
            return (y<17)&(z>-24)&~np.isin(r,['principal','batten','reed','straw','honey'])
        if i==2:
            return z>=0
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
