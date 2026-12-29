"""python -m scripts.kyoto_gion_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kyoto_gion import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='be321b',jade='158e87',gold='ffc449',silk='fff3c5',ink='1c3049',
                  head='d97833',jamb='994123',kusabi='ffcd25',eye='ffc253',draw='ffde9c',
                  drum='983324',shuttle='269598',pillar='952718',knee='cc6325')
    path = OUT/'kyoto_gion.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.45,-1],[0,26,0],128,None),
             ('interior',[.49,.36,-1],[0,5,0],17,None),
             ('section',[0,0,-1],[0,34,0],74,None),
             ('joinery',[.47,.35,-1],[5,8.3,0],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<8.6)&(z>-8)&((abs(x)<7)|(z<9.8))&(z<10.5)&(y<10.6)
        if i==2:
            return (abs(x)<15)&(z>-.52)&(z<4.55)
        if i==3:
            keep = (x>-5)&(abs(z)<1)&(y<11)&np.isin(roles,['head','jamb','kusabi'])
            tri[keep&(roles=='head'),:,0] -= 1.5
            tri[keep&(roles=='kusabi'),:,1] += 1.4
            return keep
        return np.ones(len(x),bool)
    compare('kyoto_gion',tri,rgb,views,filters)


if __name__=='__main__':
    main()
