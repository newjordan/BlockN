"""python -m scripts.tozan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tozan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(crag='766e60',earth='556854',terrace='928570',web='b56733',track='e3ac60',
                  lacquer='cb3019',canopy='254654',deck='d5955a',box='91311d',wheel='db9a48',
                  bush='ffcc77',axle='a45128',key='ffd130',haul='eec478',sheave='98442a')
    path = OUT/'tozan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    # Downstage coach (negative Z), uphill wheel.
    from core.architecture.tozan import LENGTH,GRADE
    d = LENGTH/2+.18*(LENGTH-10)
    x,y = d*np.cos(GRADE)-30,d*np.sin(GRADE)
    p = [x+1.5*np.cos(GRADE)-.48*np.sin(GRADE),y+1.5*np.sin(GRADE)+.48*np.cos(GRADE),-2.85]
    views = [('exterior',[-.47,.37,-1],[0,32,25],139,None),
             ('interior',[.62,.55,-1],[x,y+1.2,-2],8,(2,-2.6)),
             ('section',[0,0,-1],[0,35,20],107,(2,20)),
             ('joinery',[.86,.52,-1],p,2.65,None)]

    def filters(i):
        a,b,c = tri.mean(1).T
        if i==1:
            return (c<5)&~np.isin(roles,['canopy','cantrail','web','girt','pile','guard','picket','stair','stringer'])
        if i==3:
            keep = (abs(a-p[0])<.6)&(c<-2.45)&np.isin(roles,['wheel','box','bush','key','axle'])
            for r,delta in [('wheel',-.55),('key',-1.03),('box',.4)]:
                tri[roles==r,:,2] += delta
            return keep
        return np.ones(len(tri),bool)
    compare('tozan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
