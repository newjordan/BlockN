"""python -m scripts.nishinomaru_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nishinomaru import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='71854c',patrol='e1ab68',lock='ffbc21',scarf='b34b21',splice='368f93')
    path = OUT/'nishinomaru.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.78,-1],[0,8,34],152,None),
             ('interior',[.32,.28,-1],[48.2,10.3,34],8,None),
             ('section',[-1,0,0],[48.2,11,34],90,(0,48.2)),
             ('joinery',[.45,.56,-1],[-5.6,10.35,-2],2.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>43)&(z>29)&(z<45)&(tri[:,:,1].max(1)<12.15)
        if i==2:
            return x>43
        if i==3:
            keep = (z<0)&(abs(z)<3)&(y<11)&np.isin(roles,['scarf','splice','lock'])
            tri[roles=='lock',:,2] -= .64
            tri[roles=='splice',:,1] -= .34
            return keep
        return np.ones(len(tri),bool)
    compare('nishinomaru',tri,rgb,views,filters)


if __name__=='__main__':
    main()
