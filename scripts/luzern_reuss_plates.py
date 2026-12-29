"""python -m scripts.luzern_reuss_plates [--reload]"""
import sys
import numpy as np
from core.architecture.luzern_reuss import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(low="be652b",high="8c3a20",key="ffbc28",river="457f8b",oak="84421d",honey="c37934",tile="ad4127",clay="c45631",gold="edaa33",jade="286455",copper="328077",red="ab211b")
    for j in range(3):
        COLORS['west'+str(j)] = COLORS[('low','high')[j%2]]
        COLORS['east'+str(j)] = COLORS[('high','low')[j%2]]
    name = "luzern_reuss"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.68,.35,1],[0,6,0],144,None),
             ('interior',[.8,.18,.85],[0,4,0],19,(2,1)),
             ('section',[0,0,1],[0,-4,0],55,(2,0)),
             ('joinery',[.6,.5,1],[0,-1,0],10,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<3.01)&(abs(z)<.56)&np.isin(r,['key']+[s+str(j) for s in ('west','east') for j in range(3)])
            for j in range(3):
                for side,d in [('west',-1),('east',1)]:
                    q = keep&(r==side+str(j))
                    tri[q,:,0] += d*1.6
                    tri[q,:,1] += .55*j
            tri[keep&(r=='key'),:,1] += 4.1
            return keep
        if i:
            if i==2:
                return (abs(x)<32)&(r!='river')&(~np.isin(r,['oak','honey'])|(abs(x)<23.01))
            return (y<14)&(abs(x)<22)&(r!='river')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
