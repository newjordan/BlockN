"""python -m scripts.surdesti_plates [--reload]"""
import sys
import numpy as np
from core.architecture import surdesti
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ash='767885',slate='484457',smoke='555569',gold='ffc751',oak='a45f32',
                  foot='ba5733',key='42bda5',rail='ecac66',back='77351d',post='d58740')
    COLORS['return']='efaa55'
    path = OUT/'surdesti.glb'
    if '--reload' not in sys.argv:
        export(path,surdesti.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.34,-.59],[0,31,-3],76,None),
             ('interior',[.45,.45,-1],[0,9,11],31,None),
             ('section',[-1,0,0],[0,32,1],71,(0,0)),
             ('joinery',[1,.52,-.45],[7,1.2,-3],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>0)&(x<3.7)&(roles!="brace")&~np.isin(roles,['ash','slate','smoke','rafter','purlin','ridge'])&(y<16)
        if i==2:
            return x>=0
        if i==3:
            keep = (x>6)&np.isin(roles,['foot','return','key'])
            tri[keep&(roles=='return'),:,1] += .8
            tri[keep&(roles=='key'),:,0] += 1.3
            return keep
        return np.ones(len(tri),bool)
    compare('surdesti',tri,rgb,views,filters)


if __name__=='__main__':
    main()
