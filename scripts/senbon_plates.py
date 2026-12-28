"""python -m scripts.senbon_plates [--reload]"""
import sys
import numpy as np
from core.architecture import senbon
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(pillar='ec3a14', kasagi='dc3614', ink='25252f', nuki='f5591e',
                  plaque='303239', bank='50634e', terrace='92887a', reed='bc8145',
                  straw='d49b52', rush='995634', gold='ffc642', panel='ecb875', column='c04419')
    path = OUT/'senbon.glb'
    if '--reload' not in sys.argv:
        export(path, senbon.members)
    tri, rgb, roles = reload(path)
    views = [('exterior',[.27,.54,-1],[0,21,84],154,None),
             ('interior',[.42,.16,-1],[3.5,3.7,5],8,(2,1)),
             ('section',[1,.09,-.12],[3.5,33,139],68,(0,3.5)),
             ('joinery',[1,.36,-.65],[5.15,3.45,.3],1.65,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x-3.5)<3)&(z<13)&(roles!='bank')
        if i==2:
            return (z>104)&((roles=="bank")|((abs(x)<10)&((z>120)|(x>0))))
        if i==3:
            keep = (z<1)&(x>2)&(x<5.8)&np.isin(roles,['pillar','kusabi','nuki'])
            tri[roles=='kusabi',:,0] += .48
            upper = (roles=="kusabi") & (tri[:,:,1].min(1)>np.where(y<3.5,3.18,3.83))
            tri[upper,:,1] += .08
            tri[roles=='nuki',:,0] -= .51
            return keep
        return np.ones(len(tri),bool)
    compare('senbon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
