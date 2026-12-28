"""python -m scripts.suisya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suisya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(water='49b4ce', trough='d69452', bank='b76430', bucket='ffa346',
                  felloe='c65228', spoke='ecac56', boss='d68735', web='ae522c',
                  cog='ffcd73', axle='482c23', blade='bbcddb', log='dc9c50',
                  pitman='e85d20', yoke='eaac56', stile='e29a53', guide='432b23',
                  louvre='b87848', pin='313541', crank='ea8924', pier='777272')
    path = OUT/'suisya.glb'
    if '--reload' not in sys.argv:
        export(path, lambda: members(.36))
    tri, rgb, roles = reload(path)
    views = [('exterior', [.54,.36,-1], [-6,7,0], 46, None),
             ('interior', [1,.4,-.48], [2,7,-2], 19, None),
             ('section', [0,0,-1], [0,8,-3], 23, (2,-3.15)),
             ('joinery', [.38,.32,-1], [1.9,4.5,-5], 4.3, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return (x<5)&(z>-7)&(y<12)&~np.isin(roles,['board','nuki','header','kawara','rafter','plate'])
        if i == 3:
            return np.isin(roles,['web','cog','arbor','axle','pedestal'])
        return np.ones(len(tri),bool)
    compare('suisya',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
