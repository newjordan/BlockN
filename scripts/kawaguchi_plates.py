"""python -m scripts.kawaguchi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kawaguchi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(river='367783', quay='b7a486', bull='b9582d', pinion='edb243',
                  barrel='87381d', shaft='593823', coil='ffcc76', warp='ffcc76',
                  flange='15837d', spar='bc8046', clamp='dd992b', rail='df5429')
    path = OUT/'kawaguchi.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.38,.65,-1], [0,8,0], 101, None),
             ('interior', [.42,.56,-1], [28,13,-8], 16, (2,-10)),
             ('section', [0,0,-1], [0,13,-8], 90, (2,-8)),
             ('joinery', [.3,1,-.65], [18.95,2,4], 7.6, None)]

    def filters(i):
        if i == 1:
            return (tri[:,:,1].min(1)<18.99) & ~np.isin(roles,['kawara','taruki','plaster','renji','fascia'])
        if i == 3:
            tri[np.isin(roles,['bull','pinion']),:,1] += 1.2
            return np.isin(roles,['bull','pinion','barrel','shaft','flange','coil','warp'])
        return np.ones(len(tri), bool)
    compare('kawaguchi',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
