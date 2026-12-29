"""python -m scripts.hirosaki_neputa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hirosaki_neputa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tooth='be4321',rib='ebb054',pin='266a78',bed='622c23',
                  hashira='bc3321',masu='188d89',paper='ffe3ac',red='ed3520',
                  road='9e7458',gold='ffac23',sea='106e81',hijiki='ee9e32')
    path = OUT/'hirosaki_neputa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.55,1],[0,12,21],221,None),
             ('interior',[.74,.47,1],[0,6,1],31,None),
             ('section',[.03,.04,1],[0,19,0],43,None),
             ('joinery',[1,.5,.58],[0,2.72,17.35],3.45,None)]
    x,y,z = tri.mean(1).T.copy()
    heights = tri[:,:,1].copy()
    def filters(i):
        if i==1:
            keep = (x>-10.5)&(x<9.5)&(tri[:,:,1].min(1)<14)&(z<14)
            tri[keep,:,1] = np.minimum(tri[keep,:,1],14)
            return keep
        if i==2:
            tri[:,:,1] = heights
            keep = (abs(x)<14)&(tri[:,:,2].min(1)<6.8)&(z>-14)
            tri[keep,:,2] = np.minimum(tri[keep,:,2],6.8)
            return keep
        if i==3:
            keep = (abs(x)<9)&(abs(z-17)<1)&np.isin(roles,['tooth','rib','pin','bed'])
            keep &= (roles!='rib') | (z<16.45) | (abs(z-17)<.03)
            tri[keep&(roles=='bed')] -= [0,.29,0]
            tri[keep&(roles=='pin')] += [0,0,1.07]
            return keep
        return np.ones(len(x),bool)
    compare('hirosaki_neputa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
