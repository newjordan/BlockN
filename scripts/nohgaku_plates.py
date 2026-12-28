"""python -m scripts.nohgaku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nohgaku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(gravel='bcb6a5', shoe='847971', pad='928983', mat='c7c189',
                  cedar='e4b77c', pine='346c49', hashira='ba7945', rail='c33520',
                  walk='e2ad72', tier='a06136', step='ebc18a', masu='d9924a',
                  violet='593474', paper='fff3ce', scarlet='cc3321', ochre='e19523', jade='219661')
    path = OUT/'nohgaku.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.79,.85,.92], [-1,2,-1], 64, None),
             ('interior', [.32,.65,-1], [-2,2,0], 27, None),
             ('section', [-1,0,0], [0,4,-6], 32, (0,.5)),
             ('joinery', [-.65,.44,-1], [-3,5.2,-3], 2.7, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return (y<5.9) & ~np.isin(roles,['kawara','taruki','fascia','ridge','purlin','raker'])
        if i == 2:
            return x<6
        if i == 3:
            return (z<0) & np.isin(roles,['hashira','nuki','kusabi','beam','masu','hijiki','keta'])
        return np.ones(len(tri),bool)
    compare('nohgaku',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
