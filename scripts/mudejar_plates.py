"""python -m scripts.mudejar_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mudejar import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc051',boss='ffad29',lapis='14778c',green='117260',
                  kawara='bc5335',panel='572b25',frieze='dd922d',screen='9f532d',
                  floor='ead5aa',standard='8b4123',arm='dfa357',pin='18b9bd')
    path = OUT/'mudejar.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.7,.48,-1],[0,11,0],85,None),
             ('interior',[.36,-.76,-1],[0,14,7],29,(2,-3)),
             ('section',[0,0,-1],[0,16,0],40,(2,0)),
             ('joinery',[-.6,.48,-1],[-10,10.4,0],10,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12)&(y>0)&(roles!='floor')
        if i==3:
            keep = np.isin(roles,['standard','arm','pin'])&(abs(z)<1)&(x<-5)&(x>-13.1)&(y>7.2)
            tri[keep&(roles=='arm'),:,0]+=1.45
            tri[keep&(roles=='pin'),:,2]-=1.6
            return keep
        return np.ones(len(tri),bool)
    compare('mudejar',tri,rgb,views,filters)


if __name__=='__main__':
    main()
