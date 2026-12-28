"""python -m scripts.sakagura_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sakagura import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(cedar='d59651', stave='bd773e', hoop='4e3726', mash='efe0b2',
                  weight='868078', bag='efdaa2', pivot='393539', lever='ca7235',
                  sling='daa846', rice='fff8dd', floor='988473', strut='ae6434')
    path = OUT/'sakagura.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [1,.55,-.8], [0,6,0], 72, None),
             ('interior', [.34,.68,-1], [0,3,5], 23, (2,-4)),
             ('section', [0,0,-1], [0,7,12], 21, (2,11.6)),
             ('joinery', [.35,.48,-1], [4,1,-30], 7.4, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((y<8)&(abs(x)<7.8)&~np.isin(roles,["hashira","ishi","renji","sill","plaster"])&(z<17)) | (roles=='floor')
        if i==2:
            return (z<15) | (roles=='floor')
        if i==3:
            return ((x>0)&(abs(z+30)<1.1)&(y<3)&(x<7.6)) | (roles=='floor')
        return np.ones(len(tri),bool)
    compare('sakagura',tri,rgb,views,filters)


if __name__=='__main__':
    main()
