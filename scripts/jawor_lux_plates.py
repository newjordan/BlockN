"""python -m scripts.jawor_lux_plates [--reload]"""
import sys
import numpy as np
from core.architecture import jawor_lux
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ash='767885',slate='484457',smoke='555569',gold='ffc751',oak='a45f32',
                  foot='ba5733',key='42bda5',rail='ecac66',back='77351d',post='d58740')
    COLORS.update(rib='532e28',glass='6593a4',wine='a43332',azure='1b647f',pipe='e9dec1',
                  pendant='b25630',tie='eda855',cotter='25bda1',wax='ffffdc',cup='ed6732',tower='924522',rake='d39552')
    path = OUT/'jawor_lux.glb'
    if '--reload' not in sys.argv:
        export(path,jawor_lux.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.42,-.85],[0,17,0],74,None),
             ('interior',[.51,.29,-1],[0,10,15],31,None),
             ('section',[0,0,-1],[0,17,0],39,None),
             ('joinery',[-.62,.47,-1],[0,18.1,0],3.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,2].min(1)>2)&((tri[:,:,0].max(1)<6)|((roles=='board')&(y<1)))&(tri[:,:,1].max(1)<=18.3)&~np.isin(roles,['cotter','pendant','tie'])
        if i==2:
            return (z>=-.5)&(z<2)
        if i==3:
            keep = (abs(z)<1)&np.isin(roles,['pendant','tie','cotter'])
            tri[keep&(roles=='tie')] += [1.25,-1.5,0]
            tri[keep&(roles=='cotter'),:,2] -= 1.22
            return keep
        return np.ones(len(tri),bool)
    compare('jawor_lux',tri,rgb,views,filters)


if __name__=='__main__':
    main()
