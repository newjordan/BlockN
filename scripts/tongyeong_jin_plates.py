"""python -m scripts.tongyeong_jin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tongyeong_jin import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine='aa3423',jade='11816d',arm='26b5a2',tongue='cb4423',
                  ochre='ffad35',gold='ffcf48',scarlet='ef3319',hide='ffe1a2',
                  navy='1b478c',beam='85302b',seat='acdc95')
    name = 'tongyeong_jin'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.38,.54,1],[0,9,0],111,None),
             ('interior',[.35,.31,1],[0,5,1],24,None),
             ('section',[0,0,1],[0,16,0],44,(2,0)),
             ('joinery',[.63,.79,1],[0,9.4,16],4.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<1.6)&(abs(z-16)<1.6)&(y<10)&np.isin(r,['tongue','arm','jade','ochre','pine'])
            tri[keep&(r=='arm'),:,1] += .81
            tri[keep&(r=='ochre'),:,1] += 1.11
            return keep
        if i==1:
            return ((z<5)&(abs(x)<11)&(z>-14)&~np.isin(r,['beam','seat','kawara','cap','ridge','fascia'])) | np.isin(r,['board','apron']) | ((r=='beam')&(y<2))
        if i==2:
            return (abs(x)<21)&(abs(z)<21)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
