"""python -m scripts.matsuyama_tsukimi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsuyama_tsukimi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sleeve='b6421e',draw='20d4bc',ray='eba353',comb='ae3415',gold='ffbe33',
                  moon='fff6ae',paper='ffc36a',rail='db371a',pillar='942914',stay='ebaf50')
    path = OUT/'matsuyama_tsukimi.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'paper':[.57,.23,.03],'moon':[1,.8,.35]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.27,1],[0,33,-6],153,None),
             ('interior',[.52,.42,1],[0,28,4],21,None),
             ('section',[1,0,0],[0,34,-4],74,None),
             ('joinery',[.82,.65,1],[0,25,0],5.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9)&(y<32)&(z>-10)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return (x<.5)&(x>-9)&~np.isin(roles,['paper','renji','plaster','kawara'])
        if i==3:
            keep = np.zeros(len(x),bool)
            for role,delta in [('sleeve',(-.88,.42,0)),('draw',(1.24,1.54,0)),('ray',(.37,-.63,0))]:
                edges = np.flatnonzero(np.diff(np.r_[False,roles==role,False]))
                for a,b in edges.reshape(-1,2):
                    u,v,w = tri[a:b].mean((0,1))
                    if abs(u)<.5 and abs(v-25)<1:
                        keep[a:b] = z[a:b]<1
                        tri[a:b] += delta
            return keep
        return np.ones(len(x),bool)
    compare('matsuyama_tsukimi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
