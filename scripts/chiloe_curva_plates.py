"""python -m scripts.chiloe_curva_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chiloe_curva import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(knee='dc7523',post='904526',tie='b45b31',lock='ffcb16',cream='fff3cf',
                  silver='849aab',ash='62778b',slate='415369',wine='b3302a',blue='147c98',
                  ochre='d3942f',gilt='ffbd19',seat='cb7734',floor='e4b67e',sea='328792',
                  lining='e8a453',bronze='dc9134',altar='bc2724')
    name = 'chiloe_curva'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.36,.45,-1],[0,17,4],128,None),
             ('interior',[.14,.28,-1],[0,9,30],34,(2,14)),
             ('section',[-1,0,0],[0,25,20],74,(0,0)),
             ('joinery',[.52,.46,-1],[-4,13,5.2],14,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            for role,dz in [('knee',-2),('lock',-4)]:
                tri[r==role,:,2] += dz
            return (abs(z-5.2)<1)&(x<0)&(x>-9)&np.isin(r,['knee','tie','post','lock'])
        if i==1:
            return (abs(x)<14)&(y<21)&~np.isin(r,['ash','silver','slate','principal'])
        if i==2:
            return abs(x)<15
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
