"""python -m scripts.hoshimi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hoshimi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(copper='398980',rib='bf5427',runner='97351d',track='e1a34b',wheel='455461',
                  axle='de9655',stub='d79650',cotter='ffbf29',cheek='a9361f',crown='ffc953',
                  meridian='e6922e',parallel='32878a',equator='efb841',degree='ffd358',rail='cc4120')
    path = OUT/'hoshimi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.92,.45,-.44],[0,20,0],92,None),
             ('interior',[.47,.23,-1],[0,28,0],32,(2,-9)),
             ('section',[0,0,-1],[0,21,0],84,(2,0)),
             ('joinery',[.81,.34,-1],[0,37.27,-20],3.35,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            keep = (abs(x)<1)&(abs(z+20)<1)&np.isin(roles,['stub','wheel','cotter','axle','cheek'])
            tri[(roles=='cotter')&(z<-20),:,0] += .74
            tri[(roles=='cheek')&(z<-20),:,2] -= .55
            return keep
        return np.ones(len(tri),bool)
    compare('hoshimi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
