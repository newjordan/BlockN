"""python -m scripts.bizkaia_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bizkaia import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lid='d6763c',stock='b75726',die='ffbe43',pin='e32e13',cheek='258280',lever='ab5125',
                  screw='783415',red='a32316',gable='f6deb5',clay='da6334',rust='a9331e',
                  ochre='eb8846',bar='ffca58',mat='eaa543',pale='ffc884',weight='686872')
    path = OUT/'bizkaia.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,1,1],[0,8,0],158,None),
             ('interior',[.65,.42,1],[0,6,47],34,None),
             ('section',[1,0,0],[0,10,44],60,None),
             ('joinery',[.6,.78,1],[0,10,58],14,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<9)&(x<7)&(z>18)&(y<13)&(z<68)&(roles!='brace')
        if i==2:
            return (x<.2)&(x>-11)&(z>16)
        if i==3:
            keep = (abs(x)<5)&(z>25)&np.isin(roles,['stock','lid','die','pin','cheek'])
            for role,d,h in [('cheek',2,0),('pin',2,2.7),('lid',0,4.5),('die',0,2.1)]:
                k = keep&(roles==role)
                tri[k,:,0] += d*np.sign(x[k,None])
                tri[k,:,1] += h
                if role=='die':
                    tri[k,:,2] += np.sign(z[k,None]-58)*.55
            return keep
        return np.ones(len(tri),bool)
    compare('bizkaia',tri,rgb,views,filters)


if __name__=='__main__':
    main()
