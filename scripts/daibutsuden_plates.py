"""python -m scripts.daibutsuden_plates [--reload]"""
import sys
import numpy as np
from core.architecture.daibutsuden import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(cheek='ba693e', heart='cf8f56', hoop='37404b', sashihijiki='bc4727',
                  masu='e7ac66', gold='ffc557', bronze='50857b', robe='35635f', hair='1d383e',
                  lotus='cb965a', dais='775339', panel='eddbbf', packing='efb869')
    path = OUT/'daibutsuden.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [.61,.38,-1], [0,15,0], 80, None),
             ('interior', [.16,.07,-1], [0,10,0], 23, (2,-6)),
             ('section', [0,0,-1], [0,17,0], 62, (2,0)),
             ('joinery', [.85,.42,-1], [0,10.6,-17], 6, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            return (z<-13)&(abs(x)<5)&~np.isin(roles,['kawara','taruki','packing','fascia','cheek'])
        return np.ones(len(tri),bool)
    compare('daibutsuden',tri,rgb,views,filters)


if __name__=='__main__':
    main()
