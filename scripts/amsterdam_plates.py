"""python -m scripts.amsterdam_plates [--reload]"""
import sys
import numpy as np
from core.architecture.amsterdam import members, GRADE
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ij='407283',futtock='dd9955',wale='853721',tar='402822',strake='cb783b',
                  standard='b57146',way='87614d',shoe='d9a771',gib='ff7923',sole='14a698',
                  sheer='e0a568',stay='f3d596',beam='be6027',knee='de9431',shore='96502a')
    path = OUT/'amsterdam.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.88,.82,1],[-5,6,0],111,None),
             ('interior',[1,.65,.38],[-4,6,0],28,None),
             ('section',[1,0,0],[0,6,0],23,None),
             ('joinery',[.6,.63,1],[0,.85,2.4],4.9,None)]
    x,y,z = (tri.mean(1)@GRADE[:3,:3]).T
    def filters(i):
        if i==1:
            return (abs(z)<6.8)&(x<5)&(x>-15)&(y>1.3)&~np.isin(roles,['beam','stay','fall','sheer','tackle','knee'])
        if i==2:
            return (abs(z)<10)&(abs(x)<1.51)
        if i==3:
            keep = (abs(x)<1.51)&(abs(z-2.4)<1)&np.isin(roles,['way','shoe','gib','sole'])
            tri[keep&(roles=='shoe')] += [0,1,0]
            tri[keep&(roles=='gib')] += [0,.61,1.1]
            tri[keep&(roles=='sole')] += [0,.36,1.1]
            return keep
        return np.ones(len(tri),bool)
    compare('amsterdam',tri,rgb,views,filters)


if __name__=='__main__':
    main()
