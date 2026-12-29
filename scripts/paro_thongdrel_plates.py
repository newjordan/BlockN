"""python -m scripts.paro_thongdrel_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paro_thongdrel import members, COURSES
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(madder='ab3724',jade='1b907e',ochre='ee823c',drift='ffde52',court='d7ac84',
                  red='bd271c',green='169880',gold='ffbd31',blue='143771',copper='75372b',rim='d87336')
    name = 'paro_thongdrel'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.34,.53,-1],[0,17,4],126,None),
             ('interior',[.75,.43,-1],[-17,9,28],16,(2,23)),
             ('section',[-1,0,0],[0,23,27],53,(0,-18)),
             ('joinery',[1,.78,-.55],[0,5,21],7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<1)&(y<7)&(z>17)&np.isin(r,COURSES+('drift',))
            for j,role in enumerate(COURSES):
                tri[keep&(r==role),:,1] += .68*j
            tri[keep&(r=='drift'),:,1] -= 1.55
            return keep
        if i in (1,2):
            return (abs(x)<24.1)&(z>14)&((y<11.99) if i==1 else True)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
