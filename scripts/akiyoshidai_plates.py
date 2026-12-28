"""python -m scripts.akiyoshidai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akiyoshidai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cam='178489',shoe='ffa223',yoke='cb512a',axle='542421',sleeve='ad763b',
                  mast='af3721',bracket='ed853a',pine='195854',mist='6fa295',sun='d83a21',
                  silk='fff2ce',gold='ffbd31',bench='995130',rafter='cb7133')
    path = OUT/'akiyoshidai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.38,1],[0,13,0],75,None),
             ('interior',[.4,.57,1],[0,3,-2],36,None),
             ('section',[0,0,1],[0,15,0],72,None),
             ('joinery',[1,.68,.4],[12,1.35,0],3.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (roles=="board") | ((z<5)&(np.max(tri[:,:,1],axis=1)<9)&(roles!="bench"))
        if i==2:
            return (z<0)&(z>-5)
        if i==3:
            keep = (abs(x-12)<1)&(abs(z)<1)&np.isin(roles,['cam','shoe','axle','yoke','sleeve'])
            tri[keep&(roles=='yoke')] += [0,.48,0]
            tri[keep&(roles=='sleeve')] += [0,1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('akiyoshidai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
