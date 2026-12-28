"""python -m scripts.mekong_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mekong import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='318891',warp='df983c',cane='fbd277',weft='962f14',wale='852a11',
                  jade='108974',ochre='ff960b',red='d53721',linen='fff1c0',lime='8fc530',
                  pomelo='ffb81a',heel='963419',rack='cd6827',spar='268d90',root='268d90',
                  axle='ffdb38',detent='ff4024',stem='cc3517')
    path = OUT/'mekong.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.9,1.3,.55],[0,1,0],59,None),
             ('interior',[.93,.75,.55],[0,.95,0],16.5,None),
             ('section',[0,0,1],[0,2,0],6.6,None),
             ('joinery',[.68,.85,1],[-.3,4,.18],5.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        boat = (abs(x)<4)&(abs(z)<8.5)&(roles!='river')
        if i==1:
            return boat&(y<3.55)&~np.isin(roles,["pole","heel","rack"])&((x<.9)|(y>.7)&(abs(x)<1.95))
        if i==2:
            return boat&(z<.5)&(z>-3.6)
        if i==3:
            keep = boat&(abs(z)<1)&np.isin(roles,['heel','rack','root','spar','axle','detent'])
            cheeks = keep&np.isin(roles,['heel','rack'])
            tri[cheeks&(z>0)] += [0,-.63,.78]
            tri[cheeks&(z<0)] -= [0,-.63,.78]
            tri[keep&(roles=='detent')] += [0,-.63,1.96]
            tri[keep&(roles=='axle')] += [0,0,1.55]
            return keep
        return np.ones(len(tri),bool)
    compare('mekong',tri,rgb,views,filters)


if __name__=='__main__':
    main()
