"""python -m scripts.saimaa_purje_plates [--reload]"""
import sys
import numpy as np
from core.architecture.saimaa_purje import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='235676',pine='eda955',linen='fff3cc',copper='248681',
                  mast='bc612e',hook='ffbd37',jaw='188b88',stay='eeae43',pipe='ffcd69',
                  velvet='b41b3a',gold='ffad24',seat='6e1b29',rib='c67934',riser='b17c57')
    path = OUT/'saimaa_purje.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.51,-1],[0,11,0],189,None),
             ('interior',[.12,.39,-1],[0,9,3],39,None),
             ('section',[1,0,0],[0,16,-9],68,None),
             ('joinery',[.58,.85,-1],[12,.38,-9],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<14)&(z>-15)&(y<24)&~np.isin(roles,['lake','pontoon','floorbeam','linen','pine','copper','lath'])
        if i==2:
            return (abs(x)<14)&(roles!='lake')&((x<0)|np.isin(roles,['stage','riser','floorbeam','board']))
        if i==3:
            keep = (abs(z+9)<1.2)&(x>10)&(x<14)&(y<1)&np.isin(roles,['hook','jaw'])
            for s in (-1,1):
                tri[keep&(roles=='jaw')&((z+9)*s>0)] += [0,0,s*.51]
                tri[keep&(roles=='hook')&((x-12)*s>0)] += [s*.84,.72,0]
            return keep
        return np.ones(len(x),bool)
    compare('saimaa_purje',tri,rgb,views,filters)


if __name__=='__main__':
    main()
