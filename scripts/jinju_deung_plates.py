"""python -m scripts.jinju_deung_plates [--reload]"""
import sys
import numpy as np
from core.architecture.jinju_deung import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='387788',table='b33c23',saddle='158168',lock='ffbc32',
                  ray='d47d39',joist='992e1c',jade='13856b',gold='ffb83c',
                  red='ff4018',amber='ffad13',screen='177068',hashira='b6361e',
                  hijiki='1b9981',plank='dd975c',kawara='304463',rail='b32718')
    path = OUT/'jinju_deung.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1.5,.82,-1],[0,10,0],148,None),
             ('interior',[.57,.48,-1],[0,13,0],23,(2,-5)),
             ('section',[0,0,-1],[20,13,0],64,(2,-2.65)),
             ('joinery',[.66,.67,-1],[10,3.28,-2],5.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<8)&(y<15.66)&(y>7)&~np.isin(roles,['fascia','taruki','screen','pale'])
        if i==2:
            return (x<49.5)&(x>-9.5)&(roles!='water')
        if i==3:
            keep = (abs(x-10)<2)&(z<0)&np.isin(roles,['table','saddle','lock'])
            tri[keep&(roles=='saddle')] += [0,1.25,0]
            tri[keep&(roles=='lock')] += [1.45,1.6,0]
            return keep
        return np.ones(len(tri),bool)
    compare('jinju_deung',tri,rgb,views,filters)


if __name__=='__main__':
    main()
