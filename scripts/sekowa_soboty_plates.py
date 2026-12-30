"""python -m scripts.sekowa_soboty_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sekowa_soboty import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tie='b55732',king='ffbc5e',pin='11dbd9',gold='ffca42',clad='985435',
                  copper='539386',bronze='e8a542',lip='ffd766',log='ae6847',oak='612519',
                  earth='57613e',principal='ed984a',strut='ffce81',amber='ffde7a',fir='963e20')
    name = 'sekowa_soboty'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[1,.47,-.72],[0,16,-10],84,None),
             ('interior',[.29,.45,-1],[0,6,21],24,None),
             ('section',[0,0,-1],[0,12,0],34,None),
             ('joinery',[.56,.65,-1],[0,12,0],4.7,None)]

    def filters(i):
        if i==3:
            mask = (abs(z)<1)&np.isin(r,['tie','king','pin'])
            tri[r=='king',:,1] += 1.4
            tri[r=='pin',:,2] -= 1.5
            return mask
        if i==2:
            return (abs(z)<1.45)&~np.isin(r,['kawara','copper'])
        if i==1:
            return ((z>9)&(y<11)&(x<9)&~np.isin(r,['king','pin','tie']))|(r=='ishi')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
