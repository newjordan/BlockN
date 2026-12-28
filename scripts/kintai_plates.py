"""python -m scripts.kintai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kintai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(lamina='e59d5b', leaf='b46639', corbel='904123', cheek='374451', strap='374451',
                  bronze='467672', table='afac9f', foot='918c80', deck='edbc82',
                  transom='d48542', runner='fbc479', rail='c37a42', shoe='df984e')
    path = OUT/'kintai.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [2,.62,-1], [0,0,0], 100, None),
             ('interior', [.65,1,-1], [10,1,0], 16, None),
             ('section', [0,0,-1], [0,0,0], 43, (2,0)),
             ('joinery', [1,.4,-1], [-9.75,2,-2], 2.8, None)]

    def filters(i):
        if i==1:
            return ~np.isin(roles,['deck','newel','bronze','rail'])
        if i==3:
            return (tri[:,:,2].max(1)<-1.5) & np.isin(roles,['leaf','lamina','strap','cheek'])
        return np.ones(len(tri),bool)
    compare('kintai',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
