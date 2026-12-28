"""python -m scripts.gion_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gion import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(kawara='386574',mast='922715',arch='b13b1e',web='ffc368',rose='c61d49',
                  gold='ffcb49',indigo='25375e',dent='ffbf52',silk='ea4055',sword='a34224',
                  lower='ffad22',upper='32bca8',lay='dc8843',finial='ffd34b',bracket='dc5821')
    path = OUT/'gion.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.39,-1],[0,17,0],131,None),
             ('interior',[.68,.58,-1],[5,2,4],12,None),
             ('section',[0,0,-1],[0,21,0],85,None),
             ('joinery',[.58,.52,-1],[5,1.65,2],4.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<11)&(z>0)&(z<16)&(y<12) | ((roles=="board")&(abs(x)<12))
        if i==2:
            return (abs(z)<8)&(roles!='kawara')
        if i==3:
            keep = (x>3)&(x<7)&(z>1)&(z<7)&np.isin(roles,['sword','lower','upper','lay','dent'])
            tri[roles=='lower',:,0] -= 1.2
            tri[roles=='upper',:,0] += 1.2
            tri[roles=='sword',:,2] -= .98
            return keep & ((z<5) | (roles=="lay"))
        return np.ones(len(tri),bool)
    compare('gion',tri,rgb,views,filters)


if __name__=='__main__':
    main()
