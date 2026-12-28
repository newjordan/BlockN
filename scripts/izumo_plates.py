"""python -m scripts.izumo_plates [--reload]"""
import sys
import numpy as np
from core.architecture import izumo
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(gold='ffc74d',hemp='be8332',straw='ffe098',hoop='b03723',stem='d68c51',
                  bark='403938',cedar='524644',rail='d05327',panel='deac72',gable='eac18b',
                  chigi='dd9845',billet='c07c48',capital='673729',taruki='c68a52')
    path = OUT/'izumo.glb'
    if '--reload' not in sys.argv:
        export(path,izumo.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.62,.21,-1],[2,21,-21],78,None),
             ('interior',[.52,.48,-1],[0,28,1],23,(2,-6)),
             ('section',[-1,0,0],[0,24,-27],96,(0,-.01)),
             ('joinery',[.65,.48,-1],[9,21.4,-9],7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            return (x>6)&(z<-6)&(y<23.81)&((y>16)|(roles=='stem'))&(z>-14)
        if i==1:
            return (y<34.8)&(y>22)&~np.isin(roles,['panel','bark','cedar','taruki'])
        return np.ones(len(tri),bool)
    compare('izumo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
