"""python -m scripts.masugata_plates"""
import sys
import numpy as np
from core.architecture.masugata import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(road='c9b390', water='428795', pad='918777', tile='495769',
                  handrail='a43a24', plank='c69462', capbeam='bf7749', hashira='a56a41')
    path = OUT/'masugata.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.86, 1.6, -1], [16, 3, -47], 192, None),
             ('interior', [.45, 1.4, -1], [8, 2, -32], 43, None),
             ('section', [-1, 0, 0], [16, 3, -53], 40, (0, 15.99)),
             ('joinery', [.72, .33, -1], [17.8, -1.42, -54], 2.45, None)]
    x,y,z = tri.mean(1).T

    def filters(i):
        if i == 1:
            return ((y<5.5) & (z>-67) & (z<-18)) | (roles=='road')
        if i == 2:
            return ((x>11) & (x<21) & (z<-32)) | np.isin(roles, ['bed','road','water'])
        if i == 3:
            return (z>-56) & (z<-52) & np.isin(roles, ['nuki','hashira','kusabi','capbeam'])
        return np.ones(len(tri), bool)
    compare('masugata', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
