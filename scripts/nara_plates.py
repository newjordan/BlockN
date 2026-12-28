"""python -m scripts.nara_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nara import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(cheek='ba693e', heart='cf8f56', hoop='37404b', sashihijiki='bc4727',
                  masu='e7ac66', gold='ffc557', bronze='50857b', robe='35635f', hair='1d383e',
                  leaf='ffc448', lacquer='146864', pendant='dd5034', spoke='bd4422', jaw='e29351', drive='ffe04a', sole='803022', crown='90372b', rim='ba4021', petal='f1ab55', heel='a35824', paper='ffecce', dais='775339', panel='eddbbf', packing='efb869')
    path = OUT/'nara.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [.61,.38,-1], [0,12,0], 131, None),
             ('interior', [.18,.04,-1], [0,10,0], 26, (2,-9)),
             ('section', [0,0,-1], [0,17,0], 62, (2,0)),
             ('joinery', [.92,.68,-1], [0,19.8,-3.3], 2.65, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            tri[roles=='crown',:,1] += .57
            tri[roles=='drive',:,1] += .29
            keys = (roles=='drive') & (abs(x)<.17) & (z<0)
            upper = tri[:,:,1].max(1)>20.13
            tri[keys & upper,:,2] += .28
            tri[keys & ~upper,:,2] -= .28
            return (z<0)&(abs(tri[:,:,0]).max(1)<.39)&np.isin(roles,['sole','jaw','drive','spoke','crown'])
        return np.ones(len(tri),bool)
    compare('nara',tri,rgb,views,filters)


if __name__=='__main__':
    main()
