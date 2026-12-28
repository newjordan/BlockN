"""python -m scripts.kaga_haku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kaga_haku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc343',lever='da8b43',arbor='952e13',key='21d7c3',cam='d43921',
                  court='adb4ab',post='ac3722',arm='f19c42',loft='bb6235',hammer='553123',
                  stand='983523',journal='feb135',anvil='454658',rafter='d98d43')
    file = OUT/'kaga_haku.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.32,.52,-1],[0,15,0],180,None),
             ('interior',[.48,.34,-1],[0,2.2,10],10,None),
             ('section',[0,0,-1],[0,25,0],56,None),
             ('joinery',[.52,.48,-1],[-.12,2.2,10],6.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ((z>8)&(z<21)&(abs(x)<4)&(y<9))|((roles=="board")&(z>0))|((z>12)&(z<21)&(y<9)&(abs(x)<12))
        if i==2:
            return ((z>-.6)&(z<4)&(abs(x)<23))|((roles=="board")&(abs(x)<20)&(abs(z)<20))
        if i==3:
            keep = (abs(x)<4)&(z>8)&(z<12)&np.isin(roles,['lever','arbor','key','cam','hammer'])
            tri[keep&(roles=='arbor')] += [0,0,-1.2]
            tri[keep&(roles=='key')] += [0,1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kaga_haku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
