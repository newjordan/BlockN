"""python -m scripts.onomichi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.onomichi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='d84122',rail='a12619',gold='ffca42',spire='c68728',hill='758769',
                  cedar='d59046',cypress='2f918d',dog='ffcf48',bronze='528680',patina='315252',
                  rope='ffe389',masu='e4ba72',hijiki='bb3421',makito='f8eac5',taruki='ad3821')
    path = OUT/'onomichi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.59,-.66],[0,20,16],104,None),
             ('interior',[.42,.38,-1],[10,17,0],20,None),
             ('section',[0,0,-1],[-9,30,26],47,None),
             ('joinery',[-.36,.72,-1],[0,12,-2],9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(z)<8)&(x>2.99)&(y<22.8)&(y>10)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return (tri[:,:,2].min(1)<26.55)&(tri[:,:,2].max(1)>25.45)&(roles!='hill')
        if i==3:
            keep = (abs(z+2)<.33)&np.isin(roles,['cedar','cypress','dog'])
            tri[keep&(roles=='dog')] += [0,1.5,0]
            tri[keep&(roles=='cedar')] -= [.98,0,0]
            tri[keep&(roles=='cypress')] += [.98,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('onomichi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
