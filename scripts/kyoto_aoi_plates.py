"""python -m scripts.kyoto_aoi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kyoto_aoi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hub='177573',spoke='da5427',key='ffbc26',rim='633021',bed='984629',
                  cap='cd792f',axle='64302c',gold='e8a335',mast='af3223',lantern='fb6029',
                  paper='ffe8ae',verm='cf3723',taruki='b95a31',kawara='304656')
    path = OUT/'kyoto_aoi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.68,.82,1],[0,10,0],148,None),
             ('interior',[.65,.32,1],[0,5,0],14,None),
             ('section',[1,0,0],[0,15,0],37,None),
             ('joinery',[.85,.49,1],[0,3,.85],6.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return ~((roles=="shaft")&(x<-3.01))&(tri[:,:,0].min(1)>-8)&(x<8)&(abs(z)<9)&((y<9)|((roles=='mast')&(z<0)))&~((roles=='mast')&(z>0))
        if i==2:
            within = (tri[:,:,0].min(1)<8)&(tri[:,:,0].max(1)>-10)
            tri[:,:,0] = np.clip(tri[:,:,0],-10,8)
            return within&(abs(z)<9)
        if i==3:
            keep = (abs(x)<4)&(z>-4)&(z<4)&np.isin(roles,['axle','hub','spoke','rim','key','bed','cap'])
            keep &= (z>0)|(roles=='axle')
            tri[keep&(roles=='cap')] += [0,1.25,-1.95]
            tri[keep&(roles=='bed')] -= [0,1.25,1.95]
            tri[keep&(roles=='key')] += [0,0,.84]
            return keep
        return np.ones(len(x),bool)
    compare('kyoto_aoi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
