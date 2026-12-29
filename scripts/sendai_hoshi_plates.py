"""python -m scripts.sendai_hoshi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sendai_hoshi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='91a08e',gilt='ffcb42',lacquer='bc2717',band='392e38',
                  coral='ff3849',jade='13be9a',saffron='ff9633',plum='a142a6',snow='fff9df',azure='228ede',
                  lower='c56b32',upper='efae62',shaft='8e3922',draw='f9bc29',lock='43c3a7')
    path = OUT/'sendai_hoshi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.85,.52,-1],[0,19,0],171,None),
             ('interior',[.49,.24,-1],[0,13,1],29,None),
             ('section',[1,0,0],[0,25,0],54,None),
             ('joinery',[.8,.63,-1],[0,23.1,0],4.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<11)&(((z>-2)&(z<10)&(y<26))|(roles=="board"))
        if i==2:
            return ((abs(x)<2.1)|np.isin(roles,["nuki","pillar"])&(abs(x)<8))&(abs(z)<14)
        if i==3:
            keep = (abs(x)<1.6)&(abs(z)<1.6)&np.isin(roles,['upper','lower','shaft','draw','lock'])
            for role,offset in [('upper',[0,.76,0]),('lock',[1.24,.76,0]),('draw',[0,0,-1.24])]:
                tri[keep&(roles==role)] += offset
            return keep
        return np.ones(len(x),bool)
    compare('sendai_hoshi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
