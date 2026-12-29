"""python -m scripts.hue_long_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hue_long import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lacquer='ac2117',gold='ffc43c',ink='242234',red='fc4223',jade='127464',
                  ochre='da7c19',sun='ffbc35',amber='e69921',river='34868c',quay='c29c76',
                  plug='ffba22',jack='d96421',tie='832c1b',runner='612319',pearl='f9f5de')
    name = 'hue_long'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.64,-1],[0,8,0],106,None),
             ('interior',[.24,.33,-1],[0,6,10],25,(2,0)),
             ('section',[0,0,-1],[0,11,0],27,(2,0)),
             ('joinery',[.58,.55,-1],[0,14.9,0],5.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='jack',:,1] += 1.1
            tri[r=='plug',:,2] -= 1.15
            return (abs(z)<.7)&(abs(x)<4.7)&(y>13)&np.isin(r,['tie','jack','plug'])
        if i==1:
            return (abs(x)<12)&(y<9.9)&(z<21)
        if i==2:
            return (abs(x)<13)&(z<22)
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
