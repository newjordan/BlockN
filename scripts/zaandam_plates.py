"""python -m scripts.zaandam_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zaandam import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(green='196957',tile='c0502e',rust='a83920',linen='fff3ca',red='c63419',
                  rib='cf874a',wale='80371a',slider='f7be31',lip='26b7a4',pin='ee4821',
                  crosshead='ac491f',web='e58b33',blade='8a98ac',tooth='dedede',guide='78401d')
    path = OUT/'zaandam.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.58,-1],[0,8,0],65,None),
             ('interior',[.62,.28,1],[-16,10,0],26,None),
             ('section',[0,0,-1],[-16,10,0],24,None),
             ('joinery',[.65,.45,1],[-16,9.42,0],5.1,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            mask = roles=="purlin"
            tri[mask,:,2] = np.minimum(4.3,tri[mask,:,2])
            return (x<-8)&((tri[:,:,2].max(1)<5)|(roles=='purlin'))&~np.isin(roles,['green','tile','rust'])
        if i==2:
            return (x<-7)&((abs(z)<.9)|(roles=='purlin'))&(roles!='green')
        if i==3:
            for r,d in [('lip',.58),('pin',1.2),('web',-.65)]:
                mask = roles==r
                tri[mask,:,2] += d*(np.sign(z[mask,None]) if r=='lip' else 1)
            return (x<0)&np.isin(roles,['pin','web','lip','slider','crosshead'])
        return np.ones(len(tri),bool)
    compare('zaandam',tri,rgb,views,filters)


if __name__=='__main__':
    main()
