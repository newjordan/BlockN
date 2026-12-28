"""python -m scripts.mestia_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mestia import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='ae4023',hook='169687',spline='ffbc18',log='be885e',
                  pale='e5b568',rail='b44321',gold='ffce38',ridge='566572')
    path = OUT/'mestia.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.38,-1],[0,21,0],133,None),
             ('interior',[.32,.54,-1],[0,12,20],22,None),
             ('section',[0,0,-1],[0,25,20],67,None),
             ('joinery',[.46,.52,-1],[6,5,21.5],5.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            frame = np.isin(roles,['post','log']) & (z>20) & (y>10) & (y<15)
            stairs = np.isin(roles,['tread','stringer']) & (y>10) & (y<15)
            floor = np.isin(roles,['board','landing','sill','spur','hook','heel','spline','edge']) & (y>8) & (y<10)
            return (abs(x)<8)&(abs(z-20)<8)&(frame|stairs|floor)
        if i==2:
            return (abs(x)<30)&(tri[:,:,2].max(1)>20)&(tri[:,:,2].min(1)<21.5)
        if i==3:
            keep = (y<5)&(x>3.9)&(abs(z-21.5)<.4)&np.isin(roles,['heel','hook','spline'])
            tri[keep&(roles=='hook')] += [0,1,0]
            tri[keep&(roles=='spline')] -= [0,0,1.65]
            return keep
        return np.ones(len(tri),bool)
    compare('mestia',tri,rgb,views,filters)


if __name__=='__main__':
    main()
