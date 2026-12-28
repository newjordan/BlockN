"""python -m scripts.sakai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sakai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffc244',cinnabar='ca271a',ash='fff8d8',lip='318081',
                  bronze='125957',comb='b54825',hanger='75402b',tooth='efa436',
                  hijiki='c83c26',pillar='ba3722',hashira='a22c19',ridge='253346')
    path = OUT/'sakai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.46,1],[0,8,0],62,None),
             ('interior',[.32,1,.48],[0,5,0],27,None),
             ('section',[0,0,1],[0,9,0],49,None),
             ('joinery',[1,-.53,.74],[0,4.76,10.4],2.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<10)&((x*x+z*z<165)|(roles=="board")) & (roles!="ishi")
        if i==2:
            return z<0
        if i==3:
            return (z>8)&(abs(x)<1.8)&(roles!="column")&(y>4)&(y<10)
        return np.ones(len(tri),bool)
    compare('sakai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
