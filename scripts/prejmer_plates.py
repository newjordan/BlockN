"""python -m scripts.prejmer_plates [--reload]"""
import sys
import numpy as np
from core.architecture import prejmer
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ash='767885',slate='484457',smoke='555569',gold='ffc751',oak='a45f32',
                  foot='ba5733',key='42bda5',rail='ecac66',back='77351d',post='d58740')
    COLORS.update(rib='532e28',glass='6593a4',wine='a43332',azure='1b647f',pipe='e9dec1',
                  jamb='b25630',nose='eda855',log='985433',door='21716c',iron='262b35',bin='cf944c',peg='25bda1',rake='d39552')
    path = OUT/'prejmer.glb'
    if '--reload' not in sys.argv:
        export(path,prejmer.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.76,-1],[0,12,0],84,None),
             ('interior',[.56,.36,-1],[8,7,21],22,(0,-2)),
             ('section',[-1,0,0],[22,17,17],40,(0,22)),
             ('joinery',[1,.47,-.73],[2,6,19],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>17)&(x<18.4)&(y<14)
        if i==2:
            return (z>0)&(x<28)
        if i==3:
            keep = (abs(x-2)<1)&(z>16)&(y>3.51)&(y<=7)&np.isin(roles,['jamb','nose','peg'])
            tri[keep&(roles=='nose'),:,2] -= 1.12
            tri[keep&(roles=='peg'),:,0] += 1.05
            return keep
        return np.ones(len(tri),bool)
    compare('prejmer',tri,rgb,views,filters)


if __name__=='__main__':
    main()
