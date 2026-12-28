"""python -m scripts.kabuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kabuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(indigo='253565', persimmon='e45322', green='427854', crest='ffe58d',
                  mat='d2bd86', cushion='7f3349', curtain='a92232', rail='ce3921',
                  floor='cb9461', turntable='efbe76', hub='be773b', apron='bd794b',
                  hanamichi='f5b376', wing='be8654', seri='ffcb72', roller='eda442',
                  race='68564a', rim='a13721', spoke='c38558', siding='945936')
    path = OUT/'kabuki.glb'
    if '--reload' not in sys.argv:
        export(path, lambda: members(.3,.85))
    tri, rgb, roles = reload(path)
    views = [('exterior', [.55,.44,-1], [0,7,-1], 51, None),
             ('interior', [.25,1,-1], [0,4,1], 42, (2,-17)),
             ('section', [0,0,-1], [0,7,10], 34, (2,9)),
             ('joinery', [.45,.28,-1], [0,1.9,5.7], 3.8, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return (y<10.5)&(z<18)&~np.isin(roles,["nuki","kusabi","hashira","siding","plaster"])
        if i == 3:
            return np.isin(roles,['roller','race','rim','spoke','turntable'])
        return np.ones(len(tri),bool)
    compare('kabuki',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
