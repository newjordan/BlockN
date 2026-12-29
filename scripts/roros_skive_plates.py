"""python -m scripts.roros_skive_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roros_skive import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='dce6f0',felloe='ce7134',butterfly='ffbd25',boss='a93816',
                  spoke='e49c46',iron='303648',red='a52d20',trim='fff4ce',glass='ffca66',
                  kawara='506572',deck='bd8857',strut='ce8655',bearing='96421d')
    path = OUT/'roros_skive.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.38,-1],[0,17,8],116,None),
             ('interior',[-1,.35,-.48],[8,7,15],24,(0,2)),
             ('section',[0,0,-1],[8,21,0],46,(2,1.5)),
             ('joinery',[.3,.64,-1],[8,40.55,1.1],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>6)&(x<18)&(x>-10)&~np.isin(roles,['kawara','glass','red','trim'])
        if i==2:
            return (abs(x-8)<7)&(z<6)&~np.isin(roles,['kawara','rafter'])
        if i==3:
            keep = (abs(x-8)<2)&(y>39)&(z>1)&(z<2)&np.isin(roles,['felloe','butterfly'])
            keep &= (roles!='butterfly')|(abs(x-8)<.4)
            tri[keep&(roles=='butterfly')] += [0,-.56,-1.15]
            return keep
        return np.ones(len(tri),bool)
    compare('roros_skive',tri,rgb,views,filters)


if __name__=='__main__':
    main()
