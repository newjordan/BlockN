"""python -m scripts.saimaa_opera_plates [--reload]"""
import sys
import numpy as np
from core.architecture.saimaa_opera import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gilt='efb74a',copper='398581',seam='235564',chord='c67732',web='f5cb76',
                  socket='a94d23',blade='deb467',wedge='17aabb',reverse='cf2729',velvet='ba2336',
                  mast='85351c',tier='da9855',seat='762235',spire='be632e')
    file = OUT/'saimaa_opera.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.27,.84,1],[0,10,0],141,None),
             ('interior',[.36,.47,1],[0,12,30],49,None),
             ('section',[0,0,1],[0,14,52],62,None),
             ('joinery',[.72,.5,1],[26,10.02,50],3.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z<42.25)&(z>16)&(abs(x)<.61*z)&~np.isin(roles,['copper','seam','gilt'])
        if i==2:
            return (z>49.5)&(z<50.5)&(abs(x)<30)
        if i==3:
            keep = (abs(x-26)<1)&(abs(z-50)<1)&np.isin(roles,['socket','blade','wedge','reverse'])
            tri[keep&(roles=='blade')] += [0,.83,0]
            tri[keep&(roles=='wedge')] += [0,0,1.05]
            tri[keep&(roles=='reverse')] += [0,0,-1.05]
            return keep
        return np.ones(len(tri),bool)
    compare('saimaa_opera',tri,rgb,views,filters)


if __name__=='__main__':
    main()
