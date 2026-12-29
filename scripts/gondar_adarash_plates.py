"""python -m scripts.gondar_adarash_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gondar_adarash import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lime='ffdfa4',red='b73520',ink='155066',gold='ffb730',panel='318481',
                  rise='df7838',fall='f2b660',drift='16cfc4',grass='6c7945',amber='ffa530',
                  reed='bc7135',rush='d68439',straw='e9a24b',floor='b57954',juniper='893921',
                  cross='b75b35',band='552615',drop='db8140',principal='963e24')
    name = 'gondar_adarash'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'amber':[1,.45,.08]})
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.44,.49,-1],[0,16,0],112,None),
             ('interior',[.72,-.36,-1],[0,7,0],25,None),
             ('section',[1,0,0],[0,13,0],33,None),
             ('joinery',[.54,.72,-1],[0,17,0],7.4,None)]

    def filters(i):
        if i==3:
            mask = np.isin(r,['rise','fall','drift'])&(abs(x)<1)
            tri[r=='rise',:,0] -= .76
            tri[r=='fall',:,0] += .76
            tri[r=='drift',:,0] += 2.9
            return mask
        if i==2:
            return (abs(x)<1.95)&(abs(z)<15)&(r!='grass')
        if i==1:
            return (~np.isin(r,['floor','grass','band']))&(x<9)&(x>-14)&(z>-7)&(z<13)&(y<16)&(r!='grass')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
