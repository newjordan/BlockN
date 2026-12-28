"""python -m scripts.narita_plates [--reload]"""
import sys
import numpy as np
from core.architecture.narita import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(yoke='b75123',hanger='eb9a42',kusabi='ffe340',pier='bf3921',
                  rail='cf341b',arm='ef7934',post='ad3721',hide='ffebbe',lamp='ffba62',
                  band='262336',stud='3e2423',lacquer='922716',keyaki='ce4c25',
                  spindle='ed6437',core='ad4825',rafter='ead19b',axle='53352a')
    path = OUT/'narita.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.38,-1],[0,20,-2],66,None),
             ('interior',[.65,.43,-1],[0,9,-8],12,None),
             ('section',[1,0,0],[0,22,-4],56,None),
             ('joinery',[.65,.55,-1],[2.05,12.6,-9],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<13.5)&(z>-11.4)&~np.isin(roles,['kawara','cap','ridge','rafter'])
        if i==2:
            slab = (tri[:,:,0].min(1)<4.35)&(tri[:,:,0].max(1)>-4.35)
            return (slab&~np.isin(roles,['spindle','baluster'])) | np.isin(roles,['ishi','board','tread'])
        if i==3:
            keep = (z<-8)&(y<14)&np.isin(roles,['yoke','hanger','kusabi'])
            tri[keep&(roles=='kusabi'),:,2] -= 1.16
            tri[keep&(roles=='hanger'),:,1] -= 1.28
            return keep
        return np.ones(len(tri),bool)
    compare('narita',tri,rgb,views,filters)


if __name__=='__main__':
    main()
