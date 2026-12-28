"""python -m scripts.ujigawa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ujigawa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='397890',skirt='354959',railcap='df3819',baluster='be411e',
                  slat='ddac68',renji='d79852',warp='729635',weft='adc253',pin='ffb31d',
                  roller='ffbc21',guide='e55821',stop='983722',flywheel='bc7026',
                  shaft='693413',keel='dca653',pendant='cf431f',quay='af7048',arm='be391f')
    path = OUT/'ujigawa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.44,1],[0,16,0],78,None),
             ('interior',[.63,.44,1],[0,4,3],9,None),
             ('section',[1,0,0],[0,18,0],46,(0,0)),
             ('joinery',[1,.27,.86],[0,2.95,3],2.32,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (~np.isin(roles,['railcap','skirt','slat','renji','baluster','bridge','tread','stringer','landing','joist']))&(abs(x)<3.5)&(z<5.8)&(z>-.4)&(y<7.4)&(y>1.5)
        if i==2:
            return (abs(x)<4)&(~np.isin(roles,['tread','stringer','baluster','railcap']))
        if i==3:
            keep = (abs(x)<1.4)&(abs(z-3)<2)&(y>1.9)&(y<4)&np.isin(roles,
                ['shaft','flywheel','roller','bearing','guide','stop','keel'])
            tri[keep&np.isin(roles,['guide','stop','keel'])] += [.86,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('ujigawa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
