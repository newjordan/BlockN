"""python -m scripts.hongu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hongu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='526068',guide='743320',lip='ffbc30',heel='df5232',collar='c88a52',
                  hashira='bc3621',paper='fff4d9',rail='be4226',panel='943022',bark='324454',
                  cedar='445261',hijiki='cc522b',katsuogi='edb74e',altar='aa2b19')
    path = OUT/'hongu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.72,-1],[0,5,10],141,None),
             ('interior',[.57,.47,-1],[11,13,59],21,None),
             ('section',[0,0,-1],[0,12,59],44,(2,58)),
             ('joinery',[.67,.57,-1],[5,-.5,-3],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>54)&(abs(x-11)<10)&(y<18)&~np.isin(roles,['panel','king'])&((z>60)|~np.isin(roles,['paper','renji']))
        if i==2:
            return (z<70)&((abs(x)<21)|np.isin(roles,['bank','board']))
        if i==3:
            keep = (z>-5)&np.isin(roles,['guide','collar','lip','heel'])
            for role,h in [('lip',1.05),('heel',-1.05)]:
                tri[keep&(roles==role),:,1] += h
            return keep
        return np.ones(len(tri),bool)
    compare('hongu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
