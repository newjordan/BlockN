"""python -m scripts.itsukushima_plates [--reload]"""
import sys
import numpy as np
from core.architecture.itsukushima import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(dict.fromkeys('porch hashira post outrigger shimaki tie rail beam newel brace yoke strut'.split(), 'df4021'))
    COLORS.update(water='49969c', deck='dfa876', bark='544137', kasagi='202635',
                  handrail='411d19', panel='fff3d9', lattice='c84525', gilt='ffcc59',
                  katsuogi='edb961', chigi='ffda85', pile='ae643e', capbeam='ce9264')
    path = OUT/'itsukushima.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.52, .83, -1], [0, 3, -13], 116, None),
             ('interior', [.42, .82, -1], [0, 2, 0], 31, None),
             ('section', [-1, 0, 0], [0, 5, 0], 25, (0, -.5)),
             ('joinery', [.84, .34, -1], [4, -1.36, -1.4], 2.2, None)]
    x,y,z = tri.mean(1).T

    def filters(i):
        if i == 1:
            return (y<5.99) & (z>-33)
        if i == 2:
            return ((abs(x)<5) & (abs(z)<13)) | np.isin(roles,["water","bed","purlin","ridge","dais"])
        if i == 3:
            return (abs(x-4)<1) & (abs(z)<2) & np.isin(roles,['pile','nuki','kusabi','capbeam'])
        return np.ones(len(tri), bool)
    compare('itsukushima', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
