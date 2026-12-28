"""python -m scripts.nohden_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nohden import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(court='b3aa92',tatami='d4bb79',rail='a63918',hinoki='efbd81',
                  gold='f3ac23',paper='fff6cd',jaw='b44923',tongue='e49038',pad='593328',
                  draw='ffd43b',sole='936449',race='dc631e',hashira='b23817',masu='efad45')
    path = OUT/'nohden.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.32,.64,-1],[0,4,-3],114,None),
             ('interior',[.53,.41,-1],[0,5,0],26,(2,-7)),
             ('section',[1,.09,0],[0,7,-13],60,(0,0)),
             ('joinery',[.85,.55,-1],[0,1.25,-8],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<14)&(abs(z)<11)&(y<11)
        if i==2:
            return (abs(x)<12)&(z<13)
        if i==3:
            keep = (abs(x)<.9)&(z<-6)&np.isin(roles,['jaw','tongue','pad','draw','sole'])
            for role,shift in [('pad',[0,1.1,0]),('tongue',[0,.65,0]),('draw',[1.35,0,0])]:
                tri[keep&(roles==role)] += shift
            tri[keep&(roles=='jaw'),:,2] += np.sign(z[keep&(roles=='jaw')]+8)[:,None]*.65
            return keep
        return np.ones(len(tri),bool)
    compare('nohden',tri,rgb,views,filters)


if __name__=='__main__':
    main()
