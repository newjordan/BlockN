"""python -m scripts.nara_mantoro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nara_mantoro import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='e8361a',jade='148685',gold='ffbb32',arm='da7b31',drop='118585',
                  tusk='ffc426',flame='ffeb82',bronze='44796b',tie='ab3014',rafter='d34620')
    path = OUT/'nara_mantoro.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'flame':[1,.62,.08]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.34,-1],[0,19,6],156,None),
             ('interior',[.32,.25,-1],[-60,7,4],21,None),
             ('section',[0,0,-1],[0,25,12],43,None),
             ('joinery',[.63,-.59,-1],[-59.65,10,0],4.2,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x+60)<8.1)&(z>-2.45)&(z<17.45)&(y<12.73)&(roles!="plate")
        if i==2:
            return (abs(x)<10)&(z>9.6)&(z<14.5)
        if i==3:
            keep = (abs(x+60)<5.1)&(abs(z)<.5)&(y>9.44)&np.isin(roles,['arm','drop','tusk'])
            tri[keep&(roles=='tusk'),:,0] += 1.22
            tri[keep&(roles=='arm'),:,1] += .43
            rgb[keep] *= 1.35
            return keep
        return np.ones(len(x),bool)
    compare('nara_mantoro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
