"""python -m scripts.jinju_geommu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.jinju_geommu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='da3218',jade='159983',gold='ffbe32',pine='129c92',ochre='d96724',
                  pin='ffda24',blade='cdf2ff',seat='914422',dais='b34317',ridge='245969')
    path = OUT/'jinju_geommu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.33,-1],[0,17,9],153,None),
             ('interior',[.31,.57,-1],[-56,3,1],30,None),
             ('section',[0,0,-1],[0,21,16],47,None),
             ('joinery',[.32,1.45,1],[-51.44,10.85,11],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x+56)<14)&(z>-7)&(y<10.9)
        if i==2:
            return (abs(x)<14)&(z>=15.8)&(z<30)
        if i==3:
            keep = (abs(x+51.44)<4)&(abs(z-11)<4)&(y>=10)&(y<10.9)&np.isin(roles,['pine','ochre','pin'])
            tri[keep&(roles=='pin'),:,1] += 2.1
            tri[keep&(roles=='pine'),:,1] += .87
            tri[keep&(roles=="pin"),:,0] += .65
            rgb[keep] *= 1.35
            return keep
        return np.ones(len(x),bool)
    compare('jinju_geommu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
