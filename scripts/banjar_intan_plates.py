"""python -m scripts.banjar_intan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.banjar_intan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lacquer='ac2117',gold='ffc43c',ink='242234',red='fc4223',jade='127464',
                  ochre='da7c19',sun='ffbc35',amber='e69921',river='34868c',quay='c29c76',
                  slate='495162',smoke='626571',coal='373545',pin='ffba22',king='d96421',mat='e8b765',cushion='ac1720',tie='832c1b',runner='612319',pearl='f9f5de')
    name = 'banjar_intan'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.64,-1],[0,9,0],106,None),
             ('interior',[.24,.33,-1],[0,7,5],24,(2,-5)),
             ('section',[-1,0,0],[0,14,0],43,(0,-1)),
             ('joinery',[1,.46,-.63],[0,12.8,0],5.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='king',:,1] += 2
            tri[r=='pin',:,0] += 1.4
            return (abs(x)<1)&(abs(z)<6)&np.isin(r,['tie','king','pin'])
        if i==1:
            return (abs(x)<12)&(y<10.5)&(z<11)&~np.isin(r,["rib","slate","coal","smoke"])
        if i==2:
            return (abs(x)<12)
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
