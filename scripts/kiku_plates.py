"""python -m scripts.kiku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rose='dc677b',scarlet='bf3424',amber='e78921',gold='ffca46',ivory='fff3cf',
                  hoop='426360',rib='b44725',strut='238883',pin='ffc63c',slider='d97724',bench='803229')
    path = OUT/'kiku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.63,1],[0,6,0],101,None),
             ('interior',[.44,.3,1],[0,8,0],31,None),
             ('section',[0,0,1],[-30,8,0],31,None),
             ('joinery',[.36,.32,1],[5,14.8,0],10,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<15)&((z<1)|(y<2))
        if i==2:
            return (x<-15)&(z<.6)&(z>-.6) | ((x<-15)&(z<0)&(z>-3)&(y<1))
        if i==3:
            keep = (x>2)&(x<15)&(abs(z)<.6)&np.isin(roles,['rib','strut','slider','crown','pin'])
            tri[keep&np.isin(roles,['strut','crown'])] += [0,0,.8]
            tri[keep&(roles=='pin')] += [0,0,1.85]
            return keep
        return np.ones(len(tri),bool)
    compare('kiku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
