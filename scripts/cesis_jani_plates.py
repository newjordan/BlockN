"""python -m scripts.cesis_jani_plates [--reload]"""
import sys
import numpy as np
from core.architecture.cesis_jani import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='c32829',green='136864',leaf='24a584',gold='ffc12e',birch='ffd992',
                  plate='a04c23',fork='169e94',draw='ffbd16',**{'return':'fc461c'},bench='ca6227')
    path = OUT/'cesis_jani.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.25,.38,-1],[0,18,10],155,None),
             ('interior',[.37,.6,-1],[-58,4,0],31,(2,-7)),
             ('section',[0,0,-1],[0,24,20],54,None),
             ('joinery',[.63,1,1],[-58,9.12,12],5.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x+58)<14)&(y<9.65)
        if i==2:
            return (abs(x)<14)&(z>=20)&(z<35)
        if i==3:
            keep = (abs(x+58)<1.62)&(z>10)&np.isin(roles,['plate','fork','draw','return'])
            tri[keep&(roles=='fork'),:,1] += 1.05
            tri[keep&(roles=='draw'),:,2] += 1.85
            tri[keep&(roles=='return'),:,2] -= 1.85
            rgb[keep] *= 1.32
            return keep
        return np.ones(len(x),bool)
    compare('cesis_jani',tri,rgb,views,filters)


if __name__=='__main__':
    main()
