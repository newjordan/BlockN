"""python -m scripts.damo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.damo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(plinth='daa368',ochre='cc9663',sand='e5be89',runner='522e22',head='ae5d30',
                  drift='ffd561',earth='d7aa72',gold='f5ba4a',petal='de502a',
                  rim='be6831',panel='542b27',cross='f8cf52',capital='bc6032')
    path = OUT/'damo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.93,.44,-1],[0,3,0],85,None),
             ('interior',[.23,-.84,-1],[0,12,1],24,None),
             ('section',[0,0,-1],[0,5,0],49,None),
             ('joinery',[.6,.85,-1],[4,9,-28.6],5.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,2].min(1)>-8.01)&(y>0)&(abs(x)<8.6)&~np.isin(roles,['joist','earth','fascia'])
        if i==2:
            return (abs(z)<2.5)|np.isin(roles,['plate','ledger','fascia','plinth'])
        if i==3:
            # Select complete triangles by vertex bounds, never split long rails.
            a,b,c = tri.transpose(2,0,1)
            keep = ((a.min(1)>1.99)&(a.max(1)<6.01)&(b.min(1)>7.99)&
                    (b.max(1)<8.61)&(c.max(1)<-27)&np.isin(roles,['runner','head','drift']))
            tri[keep&(roles=='head')] += [0,.72,0]
            tri[keep&(roles=='drift')] += [0,1.72,0]
            return keep
        return np.ones(len(tri),bool)
    compare('damo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
