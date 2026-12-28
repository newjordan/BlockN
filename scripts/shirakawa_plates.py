"""python -m scripts.shirakawa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shirakawa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(field='86945f', pad='928983', rope='ffce68', blade='ac522a',
                  collar='b07a50', tray='ded784', reed='af8553', rush='b99865',
                  straw='c2a470', panel='a86b3e', lattice='e9b874', siding='855130')
    path = OUT/'shirakawa.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.48,.66,-1], [0,4,1], 77, None),
             ('interior', [.44,.46,-1], [0,6,-2], 21, (2,-6)),
             ('section', [0,0,-1], [0,7.5,0], 18, (2,-.3)),
             ('joinery', [.72,.39,1], [4,7.28,.16], 1.55, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return (abs(x)<9)&~np.isin(roles,['reed','rush','straw','batten','spar','siding','ridge','cap'])
        if i == 2:
            return ~np.isin(roles,['panel','lattice'])
        if i == 3:
            return (abs(z)<1)&np.isin(roles,['blade','collar','rope'])
        return np.ones(len(tri),bool)
    compare('shirakawa',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
