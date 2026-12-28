"""python -m scripts.svaneti_plates [--reload]"""
import sys
import numpy as np
from core.architecture.svaneti import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(log='b8885c',larch='915336',ridgebank='817663',shield='9f4129',
                  carving='efb361',slate='46586c',arm='ed9e31',sleeper='376883',
                  corbel='bf4325',heel='993829',floor='dab27b',joist='844023')
    path = OUT/'svaneti.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.52,-1],[0,15,15],70,None),
             ('interior',[.53,.58,-1],[0,21,0],15,(2,-1)),
             ('section',[0,0,-1],[0,14.7,0],32,(2,-.1)),
             ('joinery',[1,1.6,-.48],[.8,24,-4.3],3.5,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        local = (abs(x)<7)&(abs(z)<7)&(roles!='ridgebank')
        if i==1:
            return local&(y<23.99)&~np.isin(roles,["corbel","heel"])
        if i==2:
            return local
        if i==3:
            keep = (x>0)&(x<1.6)&(z<-3)&(z>-6)&np.isin(roles,['arm','sleeper','corbel','heel'])
            tri[keep&(roles=='arm')] += [0,.8,0]
            tri[keep&(roles=='heel')] -= [0,.18,0]
            return keep
        return np.ones(len(tri),bool)
    compare('svaneti',tri,rgb,views,filters)


if __name__=='__main__':
    main()
