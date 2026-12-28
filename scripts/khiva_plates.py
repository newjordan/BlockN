"""python -m scripts.khiva_plates [--reload]"""
import sys
import numpy as np
from core.architecture.khiva import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(walnut='a8552d',bolster='ad4922',gold='ffc163',inlay='38c9c3',azure='118699',
                  rail='ef9934',deck='e1b679',plate='92422c',girder='156275',standard='b3532a',
                  pilot='ffce50',tongue='f49627',stop='16889b',cheek='974223',joist='cb7f49')
    path = OUT/'khiva.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    assert (roles=='pilot').sum()==68*12
    views = [('exterior',[.45,.49,-1],[0,8,0],116,None),
             ('interior',[.36,-.26,-1],[0,5,0],17,(2,-4)),
             ('section',[0,0,-1],[0,11,0],45,(2,0)),
             ('joinery',[.48,.72,-1],[2.5,8.85,-22.5],2.05,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<8.2)&(z<14)
        if i==2:
            return (z<10)|(roles=="ishi")
        if i==3:
            keep = (abs(x-2.5)<.42)&(abs(z+22.5)<.42)&np.isin(roles,['cheek','stop','pilot','tongue','standard'])
            tri[keep&np.isin(roles,['pilot','tongue','standard']),:,1] += .73
            return keep&~((roles=='stop')&(z<-22.5))
        return np.ones(len(tri),bool)
    compare('khiva',tri,rgb,views,filters)


if __name__=='__main__':
    main()
