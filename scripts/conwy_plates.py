"""python -m scripts.conwy_plates [--reload]"""
import sys
import numpy as np
from core.architecture.conwy import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(slate='455365',blue='617181',panel='deb97e',wattle='ffe4ad',
                  tide='377986',float='c46532',stave='ffc14f',disk='9d4320',
                  tooth='f29a33',rack='984321',shaft='62342a',gate='d08b4a',king='ce7831')
    path = OUT/'conwy.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.39,.46,-1],[0,6,0],70,None),
             ('interior',[-.38,.26,-1],[12,11,8],38,(2,-4)),
             ('section',[0,0,-1],[12,10,0],32,(2,-.15)),
             ('joinery',[.57,.36,-1],[12.3,2,-20.7],4.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>1)&~np.isin(roles,['slate','blue','panel','tide'])
        if i==2:
            return (x>1)&(z<3)
        if i==3:
            keep = (abs(x-12)<2)&(abs(z+20)<2)&np.isin(roles,['disk','shaft','rack','tooth','stave'])
            tri[keep&(roles=='disk')&(z<-20)] -= [0,0,1.5]
            return keep
        return np.ones(len(tri),bool)
    compare('conwy',tri,rgb,views,filters)


if __name__=='__main__':
    main()
