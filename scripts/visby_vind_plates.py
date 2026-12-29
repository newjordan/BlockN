"""python -m scripts.visby_vind_plates [--reload]"""
import sys
import numpy as np
from core.architecture.visby_vind import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='b33722',cream='ffe5b2',gold='ffb732',ochre='d87c30',glass='77c6c7',
                  heel='ce6532',toe='389d98',trenail='ffcb17',felloe='db8134',spoke='e2a14c',
                  kawara='36556c',hood='267775',hub='c93621',mast='ad5132')
    path = OUT/'visby_vind.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.38,1],[0,21,-4],148,None),
             ('interior',[.55,.43,1],[0,24,12],23,None),
             ('section',[0,0,1],[0,24,0],57,None),
             ('joinery',[.57,1,.42],[0,39,23],5.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<11)&(y<29.99)&(z<17.6)&(roles!="kawara")
        if i==2:
            return (abs(x)<11)&(z<23.2)
        if i==3:
            keep = (abs(x)<.25)&(y>38.7)&(z>20.99)&np.isin(roles,['heel','toe','trenail'])
            tri[keep&(roles=='heel')] += [.8,0,0]
            tri[keep&(roles=='trenail')] += [0,.72,0]
            rgb[keep] *= 1.25
            return keep
        return np.ones(len(x),bool)
    compare('visby_vind',tri,rgb,views,filters)


if __name__=='__main__':
    main()
