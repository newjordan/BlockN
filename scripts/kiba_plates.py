"""python -m scripts.kiba_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiba import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(water='377b89', shingle='425462', cedar='da9358', pine='ffc980',
                  pin='313f46', boom='d07a39', gate='d07a39', log='ab6936', load='eead61',
                  brace='be603c', sticker='75412b', rope='ffd887', sling='ffd887', rim='252932')
    path = OUT/'kiba.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.74,-1],[0,1,-8],103,None),
             ('interior',[.62,.36,-1],[5,4.5,6],16,None),
             ('section',[-1,0,0],[5,3,1],26,(0,5)),
             ('joinery',[1,.36,-1],[7.6,6.05,2],1.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>0)&(x<10)&(z>0)&(roles!='shingle')
        if i==2:
            return (abs(x-5)<4)|np.isin(roles,['water','joist'])
        if i==3:
            return (x>5)&(x<10)&(z<3)&np.isin(roles,['hashira','kusabi','nuki','cap'])
        return np.ones(len(tri),bool)
    compare('kiba',tri,rgb,views,filters)


if __name__=='__main__':
    main()
