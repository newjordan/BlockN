"""python -m scripts.drassanes_plates [--reload]"""
import sys
import numpy as np
from core.architecture.drassanes import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea="387783",quay="beaa88",tie="ae592d",pendant="d27836",tusk="15bcbc",
                  gold="ffd342",red="c72816",rim="963917",kawara="ba5432",rib="9c5122",
                  strake="d29152",frame="a05722",stud="e7ae57",capital="a63520")
    path = OUT/'drassanes.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.36,-1],[0,11,0],83,None),
             ('interior',[.43,.28,-1],[0,11,9],42,None),
             ('section',[0,0,-1],[0,13,0],48,None),
             ('joinery',[.83,-.55,-1],[0,16.6,0],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,2].min(1)>=-6)&(tri[:,:,2].max(1)<=29)&(x<13)&~np.isin(roles,['kawara','rafter','purlin','clerestory','sea'])
        if i==2:
            return (abs(z)<.8)|np.isin(roles,['ridge','plate','quay','purlin','keel'])
        if i==3:
            keep = (abs(z)<1.1)&np.isin(roles,['tie','pendant','tusk'])
            tri[keep&(roles=='pendant')] += [0,2.15,0]
            for s in (-1,1):
                tri[keep&(roles=='tusk')&(s*x>0)] += [0,0,-s*1.64]
            return keep
        return np.ones(len(tri),bool)
    compare('drassanes',tri,rgb,views,filters)


if __name__=='__main__':
    main()
