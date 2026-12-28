"""python -m scripts.ito_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ito import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(indigo='253565', persimmon='e45322', green='427854', crest='ffe58d',
                  mat='d2bd86', cushion='7f3349', curtain='a92232', rail='ce3921',
                  floor='cb9461', turntable='efbe76', hub='be773b', apron='bd794b',
                  hanamichi='f5b376', wing='be8654', seri='ffcb72', roller='eda442',
                  race='68564a', rim='a13721', spoke='c38558', siding='945936',
                  drum='bc602c', flange='da9636', axle='323239', bearing='ffcc62',
                  strap='5c3530', pendant='be7341', cord='fff3ad', wrap='fff3ad',
                  weight='4d535a', louver='ac351b', flybar='e3aa57')
    path = OUT/'ito.glb'
    if '--reload' not in sys.argv:
        export(path, lambda: members(.3,.85))
    tri, rgb, roles = reload(path)
    views = [('exterior', [.55,.44,-1], [0,11,-1], 56, None),
             ('interior', [.25,1,-1], [0,4,1], 42, (2,-17)),
             ('section', [0,0,-1], [0,13,10], 37, (2,9.6)),
             ('joinery', [.59,.35,-1], [6,19.35,5], 2.65, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return (y<10.5)&(z<18)&~np.isin(roles,["nuki","kusabi","hashira","siding","plaster","weight","cord"])
        if i == 3:
            keep = (z<5.5)&(x>5)&(x<7.5)&np.isin(roles,['axle','drum','flange','strap','bearing','pendant','heel','cord','wrap'])
            tri[np.isin(roles,['strap','bearing','pendant','heel'])&(z<5),:,2] -= .46
            tri[roles=='axle',:,2] -= .85
            return keep
        return np.ones(len(tri),bool)
    compare('ito',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
