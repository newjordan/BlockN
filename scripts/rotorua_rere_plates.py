"""python -m scripts.rotorua_rere_plates [--reload]"""
import sys
import numpy as np
from core.architecture.rotorua_rere import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(aft='c77335',fore='914523',drift='ffbd30',lake='367984',totara='963123',
                  reed='b68b43',flax='c69753',ivory='ffe8ba',red='b62c1b',hull='843b22',prow='ad321a')
    name = "rotorua_rere"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.36,.72],[0,15,0],114,None),
             ('interior',[1,.24,.28],[0,14,0],53,(0,-20)),
             ('section',[1,0,0],[0,15,0],55,(0,0)),
             ('joinery',[.42,.56,1],[0,.35,0],8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z)<.6)&np.isin(r,['aft','fore','drift'])
            for role,d in [('aft',-1),('fore',1)]:
                tri[keep&(r==role)] += [d*.64,d*.53,0]
            for d in (-1,1):
                tri[keep&(r=='drift')&(d*x>0)] += [d*.08*2,0,2]
            return keep
        if i==1:
            return (abs(x)<33)&(r!='lake')
        if i==2:
            return (abs(x)<2)&(r!='lake')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
