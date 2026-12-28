"""python -m scripts.honmaru_plates [--reload]"""
import sys
import numpy as np
from core.architecture.honmaru import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(leaf='ebaf38', pine='164837', needle='367553', bark='452821',
                  guide='ef932b', kamoi='a85433', sill='a85433', band='992e20',
                  gold='ffc445', cove='336961', paper='ffe8b4', petal='b53622',
                  grid='94251b', mat='e8c986', heri='253948', pull='262328')
    path = OUT/'honmaru.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior',[-.38,.65,-1],[0,5,0],92,None),
             ('interior',[.16,-.13,-1],[0,4,3],18,(2,-3)),
             ('section',[0,0,-1],[0,7,0],27,(2,-.2)),
             ('joinery',[1,.46,-.54],[8,.96,8],.58,None)]

    def filters(i):
        if i==3:
            tri[np.isin(roles,['leaf','guide','stile']),:,1] += .075
            return np.isin(roles,['sill','leaf','guide','stile']) & (tri[:,:,2].mean(1)>7.85) & (tri[:,:,0].mean(1)<8.01)
        if i==1:
            return tri[:,:,1].max(1)> .91
        return np.ones(len(tri),bool)
    compare('honmaru',tri,rgb,views,filters)


if __name__=='__main__':
    main()
