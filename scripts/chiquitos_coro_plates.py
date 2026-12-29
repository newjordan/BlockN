"""python -m scripts.chiquitos_coro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chiquitos_coro import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='eabe85',foot='ae8060',red='bf2616',green='00766b',gold='ffbd22',
                  tile='c04925',clay='eb7440',lime='fff8da',ochre='f5af52',cedar='bc5523',
                  umber='55211c',pipe='9bb6bb',hammer='a43b19',punch='e88632',slip='ffca10',lock='009c91')
    name = 'chiquitos_coro'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.56,.29,-1],[0,7,0],77,None),
             ('interior',[.25,.14,-1],[0,7,21],27,(2,10)),
             ('section',[0,0,-1],[0,9,0],40,(2,-1)),
             ('joinery',[.68,.46,-1],[-6.45,13.25,0],5.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (x<0)&(abs(z)<1)&(y<13.99)&np.isin(r,['hammer','punch','slip','lock'])
            tri[keep&(r=='punch'),:,1] += 1.25
            tri[keep&(r=='lock'),:,2] -= 1.6
            tri[keep&(r=='slip'),:,2] += 1.6
            return keep
        if i==2:
            return z<2
        if i==1:
            return ~np.isin(r,['tile','clay','purlin'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
