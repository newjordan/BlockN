"""python -m scripts.kanmon_tide_plates [--reload]"""
import sys
from math import sqrt
import numpy as np
from core.architecture.kanmon_tide import members, linkage
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='287589',gold='ffbe4a',hashira='b52a1d',paper='ffeb98',rail='d83019',
                  fork='cc7438',eye='339694',journal='ffbc38',stop='ca2310',strake='713f23')
    path = OUT/'kanmon_tide.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    d = linkage(2)[0]
    x,z = d/2,-d*sqrt(3)/2
    pivot = np.array([13-x,-1,z-2])
    views = [('exterior',[.26,.82,-1],[0,8,0],125,None),
             ('interior',[.48,.32,-1],[x,4,z],18,(2,z-3)),
             ('section',[0,0,-1],[x,13,z],36,(2,z)),
             ('joinery',[.55,.55,-1],pivot,3.5,None)]
    a,b,c = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            tower = ~np.isin(roles,["sea","girder","landing","lip","fork","eye","journal","stop","tread"])
            tower &= (abs(a-x)<12.01)&(abs(c-z)<14)
            tower &= ~((abs(a-x)>8)&np.isin(roles,["rail","baluster"]))
            return tower & (tri[:,:,1].max(1)<(8.59 if i==1 else 40))
        if i==3:
            keep = (np.linalg.norm(tri.mean(1)-pivot,axis=1)<1.2)&np.isin(roles,['eye','fork','journal','stop'])
            for role,amount in [('fork',.34),('stop',.94)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += amount*np.sign(c[mask,None]-pivot[2])
            tri[keep&(roles=='eye')] += [.15,.68,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kanmon_tide',tri,rgb,views,filters)


if __name__=='__main__':
    main()
