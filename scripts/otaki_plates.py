"""python -m scripts.otaki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otaki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='327e86',pile='9b421b',brace='c77631',wind='b85c23',ledger='713420',
                  flitch='bf541b',blade='188886',packing='f1b758',wedge='ffdf26',steel='667e93',
                  board='dfab62',rail='bc2816',truck='ce4721',runner='ffc216',way='934923')
    path = OUT/'otaki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1.5,1.2,1],[0,15,0],110,None),
             ('interior',[1,.7,.45],[55,19,5],24,None),
             ('section',[1,0,0],[0,15,0],34,None),
             ('joinery',[1,.84,.7],[0,17.64,11.3],5.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,0].min(1)>=44)&~((x>48)&np.isin(roles,['board','sleeper','rail','guard','spike']))
        if i==2:
            return (tri[:,:,0].max(1)<=.6)&(tri[:,:,0].min(1)>=-4.2)&(roles!='river')
        if i==3:
            keep = (abs(x)<.7)&(z>9)&np.isin(roles,['flitch','blade','packing','wedge'])
            tri[keep&(roles=='flitch')&(x>0)] += [.83,0,0]
            tri[keep&(roles=='flitch')&(x<0)] -= [.83,0,0]
            tri[keep&(roles=='blade')] += [0,1,0]
            tri[keep&(roles=='wedge')] += [2,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('otaki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
