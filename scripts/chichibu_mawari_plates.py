"""python -m scripts.chichibu_mawari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu_mawari import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(flame='ff5023',cream='fff2a8',ink='341c24',gold='f6ad37',lacquer='bc2214',
                  race='349e96',runner='e48130',butterfly='ffe113',hub='cc5134',deck='e79543')
    path = OUT/'chichibu_mawari.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'flame':[.65,.05,.01],'cream':[.7,.55,.22]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.45,1],[0,20,-19],177,None),
             ('interior',[.43,.26,1],[0,12,0],25,None),
             ('section',[0,0,1],[0,21,0],51,None),
             ('joinery',[.48,.42,1],[4,3.5,0],4.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(y<22)&(z<2.5)
        if i==2:
            return (abs(x)<10)&(z<.1)
        if i==3:
            arc = abs(np.arctan2(tri[:,:,2],tri[:,:,0])).max(1)
            keep = ((arc<.262)&np.isin(roles,["race","runner"]))|((arc<.09)&(roles=="butterfly"))
            upper = keep&(y>3.72)
            tri[upper] += [0,.54,0]
            tri[keep&(roles=='butterfly')&(abs(z)<.45)] += [1.32,0,0]
            rgb[keep] *= 1.2
            return keep
        return np.ones(len(x),bool)
    compare('chichibu_mawari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
