"""python -m scripts.krumlov_garden_plates [--reload]"""
import sys
import numpy as np
from core.architecture.krumlov_garden import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(velvet='ac1739',gold='ffbe4a',copper='298578',jade='326887',ivory='ffe5cb',
                  shoe='c77738',saddle='399694',key='ff3920',track='51352a',glass='ffdfac')
    path = OUT/'krumlov_garden.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.74,1.1,1],[0,11,0],122,None),
             ('interior',[.22,.34,-1],[0,16,7],52,(2,-6)),
             ('section',[-1,0,0],[0,16,13],84,(0,0)),
             ('joinery',[.68,.52,-1],[21,1.9,0],4.9,None)]
    x,y,z = tri.mean(1).T
    house = (tri[:,:,0]**2+tri[:,:,2]**2).max(axis=1)<25**2
    def filters(i):
        if i==1:
            tri[:,:,2] *= -1
            return house
        if i==2:
            tri[:,:,2] *= -1
            tri[:,:,0] *= -1
            return house | (z>24)
        if i==3:
            tri[:,:,0] *= -1
            keep = (x>19)&(abs(z)<np.where(np.isin(roles,["track","stem"]),1.47,1.1))&np.isin(roles,['shoe','key','saddle','track','stem'])
            tri[keep&(roles=='saddle')] += [0,1.1,0]
            tri[keep&(roles=='key')] += [1.35,.6,-1.1]
            return keep
        return np.ones(len(tri),bool)
    compare('krumlov_garden',tri,rgb,views,filters)


if __name__=='__main__':
    main()
