"""python -m scripts.hangiya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hangiya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(web='ba4925',swallow='ef9742',fork='814124',drawkey='ffd645',jaw='286974',
                  bed='df9751',matrix='a34d29',ink='292938',woodcut='81392c',label='ffe9ac',
                  pillar='bb381b',tie='bd4921',shelf='dea669')
    path = OUT/'hangiya.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.36,-1],[0,13,0],95,None),
             ('interior',[.48,.51,-1],[2,6.5,0],15,None),
             ('section',[0,0,-1],[0,13,0],93,(2,-2)),
             ('joinery',[.68,.34,-1],[2.64,.86,-3.26],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x-2)<7)&(y>4.7)&(y<9)&~np.isin(roles,['kawara','taruki','fascia','pillar','tie'])
        if i==3:
            keep = (abs(x-2.64)<.37)&(y<1.1)&np.isin(roles,['web','swallow','fork','drawkey','jaw','heel'])
            tri[roles=='drawkey',:,0] += .66
            tri[roles=='jaw',:,1] += .45
            return keep
        return np.ones(len(tri),bool)
    compare('hangiya',tri,rgb,views,filters)


if __name__=='__main__':
    main()
