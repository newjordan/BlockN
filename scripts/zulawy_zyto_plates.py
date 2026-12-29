"""python -m scripts.zulawy_zyto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zulawy_zyto import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ground='597662',drift='ffce48',girder='9f4521',oak='cd7539',
                  kawara='ad4129',gold='ffbd39',glass='42747a',frame='482420',
                  cream='ffeab9',rye='ffb629',red='802517',fan='da833c',deck='cb9861')
    name = 'zulawy_zyto'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.58,.44,-1],[0,14,0],111,None),
             ('interior',[.21,.09,-1],[0,6,8],24,None),
             ('section',[0,0,-1],[0,16,0],77,None),
             ('joinery',[-.64,.46,-1],[7,7.75,-.4],4.2,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z)<.8)&(x>-11)&(x<11)&np.isin(r,['girder','oak','drift'])
            tri[keep&(r=='drift'),:,2] -= 1.55
            tri[keep&(r=='girder'),:,1] += 1.32
            return keep
        if i==1:
            return (z>-.6)&(abs(x)<11)&(r!='ground')
        if i==2:
            return (z>-.6)&(z<3)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
