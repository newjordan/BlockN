"""python -m scripts.suwa_ice_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suwa_ice import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ice='94c8dc',bark='daeafa',cedar='b8d4ee',red='d73919',gold='ffb535',
                  lamp='ff6429',silk='ffe4a4',king='a94224',hashira='b23219',
                  rail='e65025',renji='663222',kurin='ffba29',sole='d36a20',
                  keel='f4bb6b',stop='583232',brace='df792e',plate='922c1f')
    path = OUT/'suwa_ice.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.18,.85,-1],[0,6,0],115,None),
             ('interior',[.44,.28,-1],[0,5.6,-44],18,None),
             ('section',[0,0,-1],[0,5.5,-37],14,None),
             ('joinery',[.6,.48,-1],[1.4,.18,-37],6.2,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        tri[:] = stock
        if i in (1,2):
            a,b = (-47.9,-40) if i==1 else (-42.6,-36.8)
            keep = (tri[:,:,2].max(1)>a)&(tri[:,:,2].min(1)<b)&(abs(x)<6.2)
            tri[:,:,2] = np.clip(tri[:,:,2],a,b)
            return keep & (roles!='ice')
        if i==3:
            local = (abs(x-1.4)<.46)&(abs(z+37)<3.1)
            tri[local & (roles=='sole'),:,1] -= .65
            tri[local & (roles=='stop'),:,0] += 1.25
            return local & np.isin(roles,['keel','sole','stop'])
        return np.ones(len(tri),bool)
    compare('suwa_ice',tri,rgb,views,filters)


if __name__=='__main__':
    main()
