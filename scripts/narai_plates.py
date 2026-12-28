"""python -m scripts.narai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.narai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(guide='993b21',slider='e6ac60',sole='be7641',stile='914923',tooth='cf8849',
                  drift='ffbd16',bronze='649586',gilt='ffce57',paper='ffdfa1',indigo='283858',brace='c26232')
    path = OUT/'narai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.58,-1],[0,15,0],91,None),
             ('interior',[.47,.25,-1],[0,29.5,0],15,None),
             ('section',[0,0,-1],[0,18,0],55,None),
             ('joinery',[.59,.32,-1],[3,14,-3],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(z)<6)&(abs(x)<6)&(y>25)&(roles!='kawara')
        if i==2:
            return (z>0)&(z<13)
        if i==3:
            keep = (x>1)&(z<0)&(z>-6)&np.isin(roles,['slider','stile','sole','lintel','drift','tooth','guide'])
            keep &= ~((z<-3)&np.isin(roles,['guide','slider','stile']))
            tri[keep&(roles=='drift'),:,0] += .94
            return keep
        return np.ones(len(tri),bool)
    compare('narai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
