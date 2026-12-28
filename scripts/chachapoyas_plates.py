"""python -m scripts.chachapoyas_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chachapoyas import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(straw='cf9246',reed='b7743a',earth='903930',sun='eab053',
                  wall='b96941',ochre='ad3826',belt='423333',column='78392b',collar='25716e')
    path = OUT/'chachapoyas.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.28,.76,1],[0,5,0],71,None),
             ('interior',[.34,.62,1],[0,5,0],26,None),
             ('section',[0,0,1],[0,9,0],28,None),
             ('joinery',[.42,1,.53],[0,10.56,0],11,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        hall = x*x+z*z<14**2
        if i==1:
            walls = np.isin(roles,['plaster','wall','belt','screen','ochre','lintel'])
            return hall & ~np.isin(roles,['straw','reed','rafter','finial']) & (~walls|(z<1)|(y>13))
        if i==2:
            return hall & (z<0)
        if i==3:
            return hall & np.isin(roles,['sun','earth'])
        return np.ones(len(tri),bool)
    compare('chachapoyas',tri,rgb,views,filters)


if __name__=='__main__':
    main()
