"""python -m scripts.shiosai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shiosai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(water='488699',deck='ca905d',bark='365669',hashira='b74225',
                  leaf='ffbc36',soundboard='b44228',rib='793928',hub='f1bd74',
                  jaw='217675',tongue='cd6034',nose='cd6034',cheekpin='cd6034',
                  tusk='ffbd26',roller='ecaf4c',race='b64323',walk='e9b575')
    path = OUT/'shiosai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.52,-1],[0,4,-6],94,None),
             ('interior',[.38,.23,-1],[0,3,-18],21,(2,-22)),
             ('section',[-1,0,0],[0,5,-10],46,(0,0)),
             ('joinery',[.75,.6,-1],[0,-.34,-28.15],2.35,None)]

    def filters(i):
        if i==3:
            x,y,z = tri.mean(1).T
            keep = np.isin(roles,['jaw','joist','nose','cheekpin','tongue','tusk']) & (abs(x)<.69) & (z<-26)
            tri[roles=='tusk',:,1] += .77
            tri[roles=='jaw',:,0] += np.sign(x[roles=='jaw',None])*.18
            return keep
        return roles!='water' if i==2 else np.ones(len(tri),bool)
    compare('shiosai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
