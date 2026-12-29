"""python -m scripts.jokkmokk_eld_plates [--reload]"""
import sys
import numpy as np
from core.architecture.jokkmokk_eld import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sun='ffce91',moon='b96932',hide='e42d1f',belt='84351d',finial='edb666',
                  gold='ffb528',ember='bf2525',snow='ffefd2',lake='136474',dusk='213462',
                  flame='ff6715',ice='b1cddb',coal='403632',stage='b97948',seat='864320',riser='d39e68')
    name = 'jokkmokk_eld'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'flame':[1,.26,.01]})
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.51,1],[0,18,0],87,None),
             ('interior',[.24,.5,-1],[0,10,15],52,(2,-4)),
             ('section',[1,0,0],[0,24,0],83,(0,0)),
             ('joinery',[-.46,.65,1],[0,15.5,32],9.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='moon'] += [-2,0,2.3]
            tri[r=='hide'] += [2.9,1.2,1.25]
            return np.isin(r,['sun','moon','hide'])&(abs(x)<2.6)&(z>29)&(abs(y-15.5)<2.51)
        if i==1:
            return (y<30)&~(np.isin(r,['lake','dusk','gold','ember','snow'])&(z>32))
        if i==2:
            return abs(x)<3.5
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
