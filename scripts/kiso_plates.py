"""python -m scripts.kiso_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(steel="344352",snow="83939a",wind="bd7846",brace="bc6332",pin="fad084",spike="20252a",sleeper="ab875c")
    path = OUT/"kiso.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)


    views = [('exterior',[1,.42,-.4],[-17,-9,0],132,None),
             ('interior',[-.4,.35,-1],[-23,2,-50],15,None),
             ('section',[0,0,-1],[0,-11,0],29,(2,0)),
             ('joinery',[1,.46,-1],[1.6,-1.04,0],1.65,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<-44)&(z>-56)&(y>-1)&(roles!='snow')
        if i==2:
            return abs(z)<2
        if i==3:
            return (abs(z)<.6)&(x>0)&(y<0)&np.isin(roles,['hashira','kusabi','nuki','cap'])
        return np.ones(len(tri),bool)
    compare('kiso',tri,rgb,views,filters)


if __name__=='__main__':
    main()
