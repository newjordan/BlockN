"""python -m scripts.bizen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bizen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='929055',terrace='9e875c',brick='a54d2c',clay='d37b44',ware='b55133',
                  lip='613124',blade='cd783c',head='953f26',bolt='e8ac51',tusk='298b88',post='913d22')
    path = OUT/'bizen.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.85,-1],[0,9,2],78,None),
             ('interior',[.35,.19,-1],[16,7,-20],17,(2,-24)),
             ('section',[0,0,-1],[0,10,1],53,(2,.4)),
             ('joinery',[.82,.58,-1],[16,9,-21],2.3,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>8)&(z<-12)
        if i==2:
            return (tri[:,:,2].min(1)<2.1)&(tri[:,:,2].max(1)>.3)
        if i==3:
            keep = (x>8)&(abs(z+21)<1)&np.isin(roles,['blade','head','bolt','tusk'])
            tri[keep&(roles=='tusk')] += [.33,.62,0]
            tri[keep&np.isin(roles,['bolt','head'])] -= [0,0,.85]
            return keep
        return np.ones(len(tri),bool)
    compare('bizen',tri,rgb,views,filters)


if __name__=='__main__':
    main()
