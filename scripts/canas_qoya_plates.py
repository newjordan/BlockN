"""python -m scripts.canas_qoya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.canas_qoya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(honey='e59023',straw='ffe598',ochre='cc5726',river='298a92',rock='835b49',
                  cliff='a37759',shale='785552',post='ba5928',reed='b66924',tie='eb8c46',
                  king='cd7533',sole='ba4922',cap='e88042',drift='ffcd55',web='ffc65a',
                  mat='c78f35',rush='f7c462',rafter='c87636',knee='edaf63')
    name = 'canas_qoya'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.55,.5,-1],[0,8,0],72,None),
             ('interior',[-.8,.25,-1],[25,16,1],17,None),
             ('section',[1,.16,-.24],[0,8.7,0],2.9,None),
             ('joinery',[.63,.58,-1],[0,8.1,0],2.35,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='cap',:,1] += .3
            tri[r=='drift',:,1] += .55
            tri[r=='sole',:,1] -= .18
            return (y<9)&(abs(x)<.398)&(abs(z)<1.02)&np.isin(r,['cap','drift','sole','honey','straw','ochre'])&((abs(x)<.1)|~np.isin(r,['cap','drift','sole']))
        if i==2:
            return (x<.081)&(x>-.82)&(y>7)&((x<-.1)|~np.isin(r,['rush','mat']))
        if i==1:
            return (x>21)&(z>=-4)&(y>=11)&~np.isin(r,["rock","shale","cliff"])&((x>=25)|~np.isin(r,['reed','lath','honey','straw','ochre']))
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
