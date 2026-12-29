"""python -m scripts.kanda_matsuri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanda_matsuri import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(crosshead='147974',pendant='cd4523',tusk='ffb825',pole='793725',
                  gold='e8a335',mast='af3223',lantern='fb6029',paper='ffe8ae',
                  verm='cf3723',taruki='b95a31',pile='68352a',kawara='304656')
    path = OUT/'kanda_matsuri.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.64,1],[0,14,0],188,None),
             ('interior',[.68,.36,1],[0,19.5,0],19,None),
             ('section',[1,0,0],[0,26,0],57,None),
             ('joinery',[.74,.48,1],[0,20,4],14,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9)&(abs(z)<9)&(y<23.55)&(y>15)&~np.isin(roles,["masu","hijiki"])
        if i==2:
            tri[:,:,2] = np.clip(tri[:,:,2],-14,14)
            return (x<.1)&(x>-10)&(abs(z)<14)
        if i==3:
            keep = (abs(x)<7)&(abs(z-4)<1)&np.isin(roles,['pendant','crosshead','tusk'])
            tri[keep&(roles=='pendant')] -= [0,1.15,0]
            for s in (-1,1):
                tri[keep&(roles=='tusk')&(s*x>0)] += [0,1.55,s*1.5]
            return keep
        return np.ones(len(x),bool)
    compare('kanda_matsuri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
