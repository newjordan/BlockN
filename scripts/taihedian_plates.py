"""python -m scripts.taihedian_plates [--reload]"""
import sys
import numpy as np
from core.architecture import chinese, taihedian
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for role,kind in chinese.KINDS.items():
        COLORS[role] = bytes(chinese.PALETTE.get(role,chinese.PALETTE.get(kind,chinese.MARBLE))[:3]).hex()
    COLORS.update(marble='dfd7c7',paving='cfcabc',well='218084',leaf='ffd24f',mirror='194268',
                  pearl='ffe696',lip='bf3222',trimmer='ba3823',pendentive='ef9621',gong='bc3921',
                  qiao='348687',shengdou='ffc253',sandou='ffbb54',ludou='b95125',inner_column='aa281d')
    path = OUT/'taihedian.glb'
    if '--reload' not in sys.argv:
        export(path,taihedian.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.48,.42,-1],[0,12,0],119,None),
             ('interior',[.18,.08,-1],[0,9,2],16,(2,-3)),
             ('section',[-1,0,0],[0,16,0],76,(0,-.1)),
             ('joinery',[.21,-1,-.33],[0,13.55,1.87],10,None)]

    def filters(i):
        if i==3:
            return np.isin(roles,['well','leaf','mirror','pearl','lip','trimmer','pendentive'])
        if i==1:
            x,y,z = tri.mean(1).T
            return (abs(x)<11)&(z<11)&(y>4)&(y<15)&~np.isin(roles,["core_fill"])
        return np.ones(len(tri),bool)
    compare('taihedian',tri,rgb,views,filters)


if __name__=='__main__':
    main()
