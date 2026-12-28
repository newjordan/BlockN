"""python -m scripts.bandjoun_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bandjoun import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(straw='cc913e',rush='9c5826',reed='e4b457',ivory='ffeac0',ochre='bb5029',
                  ring='c27938',spar='873727',drift='ffd141',ebony='46271e',earth='be7854')
    path = OUT/'bandjoun.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.33,-1],[0,15,0],59,None),
             ('interior',[.35,.48,-1],[0,4,-7],17,(2,-12)),
             ('section',[0,0,-1],[0,16,0],46,None),
             ('joinery',[.8,.64,-1],[-1,19.3,-10],3.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<11)&~np.isin(roles,['reed','rush','straw','rib'])
        if i==2:
            keep = tri[:,:,2].max(1)>0
            tri[keep,:,2] = np.maximum(tri[keep,:,2],0)
            return keep
        if i==3:
            keep = (z<-7)&(x<0)&(x>-2.1)&np.isin(roles,['ring','spar','drift'])
            tri[keep&(roles=='drift')] += [0,1.55,0]
            tri[keep&(roles=='spar')] += [0,.67,0]
            return keep
        return np.ones(len(tri),bool)
    compare('bandjoun',tri,rgb,views,filters)


if __name__=='__main__':
    main()
