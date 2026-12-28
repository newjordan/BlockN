"""python -m scripts.krumlov_plates [--reload]"""
import sys
import numpy as np
from core.architecture.krumlov import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbf45',ivory='ffedc5',copper='39877a',glass='324855',jade='206961',
                  velvet='aa2036',post='9a3924',pin='26cfbe',pole='df9936',line='ffdb77',bed='a74324')
    file = OUT/'krumlov.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.85,.45,-1],[0,20,0],130,None),
             ('interior',[.065,.19,-1],[0,12,16],39,None),
             ('section',[0,0,-1],[0,18,0],58,None),
             ('joinery',[.43,.48,-1],[11,1.75,.86],3.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (tri[:,:,2].min(1)>-13)&(y<23.35)&(abs(x)<21)&~np.isin(roles,["balcony","ishi"])
        if i==2:
            return (z>0)&(z<6)
        if i==3:
            keep = (abs(x-11)<2)&(abs(z-.86)<1)&np.isin(roles,['bed','pin','pole','axle','wheel','cleat','journal'])
            tri[keep&(roles=='pin')] += [0,0,-1.45]
            tri[keep&(roles=='pole')] += [0,.92,0]
            return keep
        return np.ones(len(tri),bool)
    compare('krumlov',tri,rgb,views,filters)


if __name__=='__main__':
    main()
