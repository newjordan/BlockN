"""python -m scripts.foumban_plates [--reload]"""
import sys
import numpy as np
from core.architecture.foumban import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='b76239',straw='e5ac51',rush='cc8c42',black='432829',gold='ffca46',
                  screen='703728',red='ff5429',reed='9e5532',ivory='ffeabc',pillar='63301e',
                  hoop='de842d',saddle='b83824',stool='743824',drift='ffce44',dais='c18d63')
    path = OUT/'foumban.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.54,-1],[0,13,-4],134,None),
             ('interior',[.28,.3,-1],[0,9,17],31,None),
             ('section',[0,0,-1],[0,24,17],56,None),
             ('joinery',[.58,.75,-1],[0,34.6,23.875],4.9,None)]
    stock = tri.copy()
    x,y,z = tri.mean(1).T
    def filters(i):
        tri[:] = stock
        if i==1:
            return (z>7)&(z<37)&(abs(x)<21)&(y<21)&~np.isin(roles,['straw','rush','black','earth'])
        if i==2:
            tri[:,:,2] = np.maximum(tri[:,:,2],17)
            return (stock[:,:,2].max(1)>17)&(np.hypot(x,z-17)<24)&(roles!='earth')
        if i==3:
            tri[roles=='saddle',:,1] += .62
            tri[roles=='drift',:,1] += 1.86
            tri[roles=='stool',:,1] -= .33
            return (abs(stock[:,:,0]).max(1)<1.515)&(z>22)&np.isin(roles,['hoop','saddle','stool','drift'])
        return np.ones(len(tri),bool)
    compare('foumban',tri,rgb,views,filters)


if __name__=='__main__':
    main()
