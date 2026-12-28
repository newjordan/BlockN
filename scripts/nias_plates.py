"""python -m scripts.nias_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nias import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(palm='584335',fibre='74533b',red='bd341b',ochre='ffb325',rail='432321',
                  gableboard='733625',raker='c36933',key='ffc331',sleeper='733824',
                  floor='cb9056',verge='b43c20',principal='ae5827',pile='503126')
    path = OUT/'nias.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.91,.42,-1],[0,15,-3],81,None),
             ('interior',[.42,.52,-1],[0,12,17],29,None),
             ('section',[0,.02,-1],[0,17,0],53,None),
             ('joinery',[-.55,.55,-1],[3.55,1.65,-23.2],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>10)&(y>7.99)&(tri[:,:,1].max(1)<20)&~np.isin(roles,['palm','fibre','purlin','verge','joist','prop'])
        if i==2:
            return (tri[:,:,2].max(1)>=-2)&(tri[:,:,2].min(1)<=2)
        if i==3:
            keep = (z<-22)&(z>-24)&(x>0)&np.isin(roles,['raker','key','sleeper'])
            tri[keep&(roles=='key')] += [-.45,1,-1.65]
            tri[keep&(roles=='raker')] += [1.5,1.5,0]
            return keep
        return np.ones(len(tri),bool)
    compare('nias',tri,rgb,views,filters)


if __name__=='__main__':
    main()
