"""python -m scripts.shoin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shoin import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(leaf='f9ca5f', pine='18493e', needle='48754e', bark='562e23',
                  tatami='e8d594', heri='214542', nail='ffae32', clip='657484',
                  lip='9aaabb', sleeper='c78447', walk='d18c50', shoe='847c74')
    path = OUT/'shoin.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [1,.74,-.62], [12,5,28], 95, None),
             ('interior', [.42,.55,-1], [0,2,1], 18, (2,-3.8)),
             ('section', [0,0,-1], [0,6,0], 31, (2,0)),
             ('joinery', [.55,-.42,1], [.125,.67,-7.35], .48, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<8)&(y<4.9)&(z>-3.8)
        if i==2:
            return z<11
        if i==3:
            return (z<-7)&np.isin(roles,['lip','clip','nail','sleeper','board'])
        return np.ones(len(tri),bool)
    compare('shoin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
