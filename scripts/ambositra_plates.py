"""python -m scripts.ambositra_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ambositra import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(socket='703a22',ray='cf762d',drift='16a89e',panel='c97440',screen='f6cc84',
                  lozenge='efb969',boss='972f1e',shingle='82382a',ochre='ab5131',gable='db894c',
                  terrace='96785e',plinth='665148',step='bfa283',horn='e8b051',mast='93351d')
    path = OUT/'ambositra.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.32,1],[0,21,3],78,None),
             ('interior',[1,.79,.38],[0,14,0],21,None),
             ('section',[0,0,1],[0,24,0],55,None),
             ('joinery',[-.28,.62,1],[7.1,12.3,7.5],5.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,0].max(1)<5.8)&(x>-10)&(tri[:,:,1].max(1)<=17.01)&((roles!="board")|(y<13))&(roles!="tie")&(roles!="joist")&(tri[:,:,1].min(1)>=11.99)
        if i==2:
            return (abs(x)<11)&(z<1)&(z>-8.85)&(roles!="gable")
        if i==3:
            keep = (x>5)&(x<10)&(z>5)&(z<10)&(abs(y-12)<1)&np.isin(roles,['socket','ray','drift'])
            tri[keep&(roles=='ray')] += [0,1,0]
            tri[keep&(roles=='drift')] += [-1.15,0,1.15]
            return keep
        return np.ones(len(tri),bool)
    compare('ambositra',tri,rgb,views,filters)


if __name__=='__main__':
    main()
