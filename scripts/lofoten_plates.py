"""python -m scripts.lofoten_plates [--reload]"""
import sys
import numpy as np
from core.architecture.lofoten import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='a53320',gold='fbbf59',tar='433533',pine='795138',umber='543c33',
                  stave='ac602f',tie='c99959',crook='e27723',trenail='36bcb2',crest='bb4b1e',
                  web='af7746',futtock='df9655',king='bb6133',slip='656263',wale='dba44c')
    path = OUT/'lofoten.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.85,.55,-1],[0,13,0],94,None),
             ('interior',[.36,.25,-1],[0,14,6],39,(2,-4)),
             ('section',[0,0,-1],[0,14,0],42,(2,-1)),
             ('joinery',[-.8,.52,-1],[-10,10.5,-1],8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<20)&(x<12)&~np.isin(roles,["purlin","keelson"])&~((y>12.75)&np.isin(roles,["tar","pine","umber"]))
        if i==2:
            return (z<5)|(roles=="slip")
        if i==3:
            keep = (x<0)&(abs(z)<1)&np.isin(roles,['stave','tie','trenail','crook'])
            tri[keep&(roles=='crook'),:,2] -= 1.3
            tri[keep&(roles=='trenail'),:,2] -= 2.5
            return keep
        return np.ones(len(tri),bool)
    compare('lofoten',tri,rgb,views,filters)


if __name__=='__main__':
    main()
