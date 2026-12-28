"""python -m scripts.awa_ningyo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_ningyo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(race='bb5926',lap='994225',key='ffbe28',shoe='159da0',post='ad2921',arm='e36e29',lamp='ff5321',obi='efaf28',face='fff3d7',robe='b91e31',hair='251c29',mat='d2b576',tier='854622',cap='293845',ring='da9822')
    path = OUT/'awa_ningyo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.41,1],[0,16,6],144,None),
             ('interior',[.31,.65,1],[0,3,0],25,None),
             ('section',[0,0,1],[0,19,0],65,None),
             ('joinery',[1,.66,.24],[6,1.8,.2],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<13)&(abs(z)<13)&(y<9)&((z<2)|~np.isin(roles,['tier','mat']))
        if i==2:
            return (abs(x)<24)&(abs(z)<2)
        if i==3:
            q = np.arctan2(z,x)*96/(2*np.pi)
            keep = (((roles=='lap')&(q>-.001)&(q<5.001)) |
                    ((roles=='race')&(q>-4.001)&(q<1.001)) |
                    (np.isin(roles,['key','shoe'])&(q>0)&(q<1)))
            tri[keep&(roles=='race'),:,1] += .55
            tri[keep&(roles=='shoe'),:,1] += 1.18
            tri[keep&(roles=='shoe'),:,2] -= 1.15
            tri[keep&(roles=='key'),:,1] += 1.3
            return keep
        return np.ones(len(tri),bool)
    compare("awa_ningyo",tri,rgb,views,filters)


if __name__=='__main__':
    main()
