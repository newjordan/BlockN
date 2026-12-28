"""python -m scripts.tomioka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tomioka import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(brick='ae5135', glass='9cc0cc', sash='fff3db', silk='fff1ac',
                  strap='33383d', bolt='eaa53d', queen='cd8139', principal='b25b2e',
                  pulley='c68536', belt='392927', basin='ae5929', floor='b29e86')
    path = OUT/'tomioka.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [1,.54,-.58], [0,5,0], 101, None),
             ('interior', [.52,.5,-1], [0,3,3], 15, (2,-1)),
             ('section', [0,0,-1], [0,5,0], 21, (2,-.55)),
             ('joinery', [.56,.3,-1], [3,7.55,0], 4.6, (2,-.6))]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((y<6.41)&(abs(x)<7.7)&(z<15)) | (roles=="floor")
        if i==2:
            return (z<4) | (roles=="floor")
        if i==3:
            return (abs(z)<.5)&~np.isin(roles,["shaft","floor","purlin","rafter","kawara"])
        return np.ones(len(tri),bool)
    compare('tomioka',tri,rgb,views,filters)


if __name__=='__main__':
    main()
