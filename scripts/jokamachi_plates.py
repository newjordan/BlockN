"""python -m scripts.jokamachi_plates"""
import numpy as np
from core.architecture.jokamachi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main(rebuild=True):
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(road='c9b390', water='428795', pad='918777', tile='495769', diamond='354152',
                  joint_bed='eddfcd', boards='c18c5c', loft_board='deb271', shutter='ac6941',
                  lattice='533324', rail='ad3825', earth='ae906e', hashira='a56a41', shelf='dda861')
    path = OUT/'jokamachi.glb'
    if rebuild:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.46, 1.25, -1], [0, 1, 0], 106, None),
             ('interior', [.52, 1, -1], [10, 1, 19], 12, (2, 14.6)),
             ('section', [-1, 0, 0], [0, 4, 7], 36, (0, -.02)),
             ('joinery', [-.6, .45, -1], [-3, 4.46, 16], 1.9, None)]
    x, y, z = tri.mean(1).T

    def filters(i):
        if i == 1:
            return (x>6.6) & (x<13.4) & (z<26) & (y<3.7) & ~np.isin(roles, ['plaster','tile'])
        if i == 2:
            return ((x<6) & (x>-6)) | np.isin(roles, ["bed", "water", "road"])
        if i == 3:
            return (z<17) & (z>15) & (x<0) & (x>-6)
        return np.ones(len(tri), bool)
    compare('jokamachi', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
