"""python -m scripts.kitamaebune_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kitamaebune import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(strake='b96132', wale='372923', rail='c4381d', screen='efddaf',
                  canvas='fff9da', runner='c55226', way='663528', shore='efa754',
                  rib='d28a42', shiki='985130', mast='bd834a', caprail='30272b')
    path = OUT/'kitamaebune.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [.41,.74,-1], [0,4,-3], 46, None),
             ('interior', [.45,.92,-1], [0,3,-3], 16, (2,-10)),
             ('section', [0,0,-1], [0,6,0], 26, (2,-1)),
             ('joinery', [.64,.28,-1], [2,1.6,0], 5, (2,-.85))]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<4.6)&~np.isin(roles,["board","beam","mast","coaming"])&(y-.08*z<5.24)&(z<5)
        if i==2:
            return z<2
        if i==3:
            return (abs(x)<4.6)&(tri[:,:,2].max(1)<1.1)&(y<4)
        return np.ones(len(tri),bool)
    compare('kitamaebune',tri,rgb,views,filters)


if __name__=='__main__':
    main()
