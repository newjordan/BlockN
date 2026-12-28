"""python -m scripts.sendai_star_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sendai_star import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(case='bc5225',slide='ffbf62',key='23b6bb',gold='ffb633',red='e3374b',
                  aqua='1ba8ac',violet='8545b1',paper='fff0cb',post='923929',rail='da4723')
    path = OUT/'sendai_star.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.59,1],[0,23,12],181,None),
             ('interior',[.55,.51,1],[0,4,0],24,None),
             ('section',[0,0,1],[0,33,0],76,None),
             ('joinery',[.48,.78,1],[9,6,0],10,None)]
    x,y,z = tri.mean(1).T
    pillar = (abs(x)<1)&(abs(z)<1)&(roles=="shinbashira")
    top = tri[pillar].copy()
    def filters(i):
        if i==1:
            tri[pillar,:,1] = np.minimum(top[:,:,1],8.15)
            return pillar | (abs(x)<10)&(abs(z)<10)&(y<8.15)&~np.isin(roles,['case','slide','key'])
        if i==2:
            tri[pillar,:,1] = top[:,:,1]
            return (abs(x)<15)&((abs(z)<2.01)|((abs(z)<3)&np.isin(roles,["cap","nuki","girder"])))&~np.isin(roles,['rail'])
        if i==3:
            keep = (x>4.8)&(y<7)&np.isin(roles,['case','slide','key'])&(abs(z)<1)&(x<14)
            tri[keep&(roles=='slide'),:,1] += 1.45
            for s in (-1,1):
                mask = keep&(roles=='key')&(s*(x-7.5)>0)
                tri[mask,:,2] += 3.6*s
            return keep
        return np.ones(len(tri),bool)
    compare('sendai_star',tri,rgb,views,filters)


if __name__=='__main__':
    main()
