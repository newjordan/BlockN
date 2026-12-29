"""python -m scripts.hita_gion_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hita_gion import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cam='f7a630',bow='16b8ad',slider='ffa942',guide='bb5724',gold='ffc447',
                  mask='fff2cd',ink='241820',jade='139792',robe='e53620',lamp='ff5426',
                  hashira='b73816',bracket='db6329',sleeve='ffb137',paper='f9ddab')
    path = OUT/'hita_gion.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'lamp':[.86,.14,.02]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.36,1],[0,25,7],119,None),
             ('interior',[.42,.27,1],[0,4,3],14,None),
             ('section',[0,0,1],[0,27,0],69,None),
             ('joinery',[1,.34,.46],[0,2.45,3.5],4.2,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<8)&(y<8.6)&((z<5.6)|(y<.41))
        if i==2:
            return (abs(x)<8)&(z<4.6)
        if i==3:
            keep = (abs(x)<.81)&(y<4.7)&np.isin(roles,['cam','bow','slider','guide'])
            tri[keep&(roles=='cam'),:,0] += 1.05
            tri[keep&(roles=='guide'),:,2] -= 1.1
            rgb[keep] *= 1.2
            return keep
        return np.ones(len(x),bool)
    compare('hita_gion',tri,rgb,views,filters)


if __name__=='__main__':
    main()
