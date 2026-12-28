"""python -m scripts.akita_bowl_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akita_bowl import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sleeve='149886',heel='cd6731',head='dc9742',cross='ffcb24',fore='ce2124',
                  bamboo='abb052',gold='ffbd36',cream='fff4bf',amber='ffae21',red='d42a14',
                  post='a8381a',court='c39976',seal='922114',paper='ffffff',seat='e06c30')
    path = OUT/'akita_bowl.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.68,-.32],[0,10,0],123,None),
             ('interior',[.45,.38,-1],[0,9,38],24,None),
             ('section',[1,0,0],[0,18,0],115,None),
             ('joinery',[.6,.44,-1],[0,24,0],3.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<15)&(z>25)&(z<49)&(roles!='kawara')&(roles!='rafter')
        if i==2:
            return ((abs(x)<4)&(abs(z)>25)) | ((abs(x)<8.95)&(abs(z)<25)&(roles!='court'))
        if i==3:
            offsets = dict(heel=(0,-.87,0),head=(0,.87,0),cross=(0,0,-1.1),fore=(1.1,0,0),sleeve=(0,0,0))
            keep = (abs(x)<1)&(abs(z)<1)&np.isin(roles,list(offsets))
            for role,offset in offsets.items():
                tri[keep&(roles==role)] += offset
            return keep
        return np.ones(len(tri),bool)
    compare('akita_bowl',tri,rgb,views,filters)


if __name__=='__main__':
    main()
