"""python -m scripts.jawor_plates [--reload]"""
import sys
import numpy as np
from core.architecture import jawor
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ash='767885',slate='484457',smoke='555569',gold='ffc751',oak='a45f32',
                  foot='ba5733',key='42bda5',rail='ecac66',back='77351d',post='d58740')
    COLORS.update(rib='532e28',glass='6593a4',wine='a43332',azure='1b647f',pipe='e9dec1',
                  queen='b25630',strainer='eda855',peg='25bda1',rake='d39552')
    path = OUT/'jawor.glb'
    if '--reload' not in sys.argv:
        export(path,jawor.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.42,-.85],[0,14,0],74,None),
             ('interior',[.51,.29,-1],[0,9,20],31,None),
             ('section',[0,0,-1],[0,16,0],36,(2,0)),
             ('joinery',[-.62,.47,-1],[4.45,25.35,-.32],3.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>10)&(x<6)&(y<18.3)
        if i==2:
            return (z>=-.5)&(z<2)
        if i==3:
            keep = (abs(z)<1)&np.isin(roles,['queen','peg','strainer'])
            tri[keep&(roles=='strainer'),:,0] -= 1.52
            tri[keep&(roles=='peg'),:,2] -= 1.2
            return keep
        return np.ones(len(tri),bool)
    compare('jawor',tri,rgb,views,filters)


if __name__=='__main__':
    main()
