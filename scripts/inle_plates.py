"""python -m scripts.inle_plates [--reload]"""
import sys
import numpy as np
from core.architecture.inle import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='348493',gilt='ffbf38',screen='bc4228',spire='cc6223',
                  balance='de431b',standard='67311e',heald='119287',silk='ffe99f',
                  pin='ffca23',pivot='ffb925',eye='cd3514',treadle='ea921e',
                  harness='cf6c26',hashira='a02e16',kawara='365c56',fascia='ffba39')
    path = OUT/'inle.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.56,-1],[0,10,0],94,None),
             ('interior',[.44,.36,-1],[26,2,-13],16,(2,-16)),
             ('section',[0,0,-1],[0,15,0],50,(2,0)),
             ('joinery',[1,.45,-.55],[26,1.44,-13],4.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<6.5)&(x>15)&(z<0)&~np.isin(roles,['fascia','taruki','kawara'])
        if i==2:
            return (abs(x)<12)&(roles!='lake')
        if i==3:
            return (abs(x-26)<1.4)&(abs(z+13)<1)&(y>0)&(y<3)
        return np.ones(len(tri),bool)
    compare('inle',tri,rgb,views,filters)


if __name__=='__main__':
    main()
