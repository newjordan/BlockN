"""python -m scripts.sanmon_plates"""
import numpy as np

from core.architecture.sanmon import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(soseki='868483', lotus='bab8af', hashira='ae4027', masu='db9951',
                  hijiki='ae4027', makito='edc584', kanawa='ba522c', ari='be542c',
                  rail='ce4020', baluster='db6632', lattice='954226', komisen='ffcc53')
    path = OUT/'sanmon.glb'
    export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.52,.28,-1], [0,12,0], 43, None),
             ('interior', [.65,.65,-1], [0,11,0], 32, (2,-4.5)),
             ('section', [-1,0,0], [0,12,0], 30, (0,2)),
             ('joinery', [.72,.32,-1], [2.5,7.5,-5.6], 5.5, None)]

    def filters(i):
        if i == 1:
            return tri[:,:,1].max(1) <= 16.01
        if i == 3:
            return (tri[:,:,1].max(1) < 9.3) & np.isin(roles, ['hashira','masu','hijiki','makito','kanawa','kusabi','nuki'])
        return np.ones(len(tri), bool)

    compare('sanmon', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
