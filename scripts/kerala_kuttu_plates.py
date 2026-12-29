"""python -m scripts.kerala_kuttu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kerala_kuttu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(copper='be6039',oxide='ac4c2b',rose='d57949',brass='ffb92e',
                  red='ae2223',teal='167579',mat='e2ad6a',path='e2b68e',grass='537341',
                  pool='29878d',tie='853521',drop='cf7336',heel='ffbf14',slide='188f93')
    name = "kerala_kuttu"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.45,.52,-1],[0,16,0],144,None),
             ('interior',[.31,.64,-1],[0,5,23],49,(2,2)),
             ('section',[0,0,-1],[0,23,20],62,(2,19)),
             ('joinery',[.65,.64,-1],[0,18,20],13,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='drop',:,1] += 5
            tri[r=='heel',:,2] -= 5
            tri[r=='slide',:,2] += 5
            return (abs(z-20)<3)&np.isin(r,['tie','drop','slide','heel'])
        if i==1:
            return (abs(x)<24)&(y<11.95)&(z<45)
        if i==2:
            return (abs(x)<29)&(z<48)
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
