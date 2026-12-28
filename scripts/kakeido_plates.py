"""python -m scripts.kakeido_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kakeido import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(heel="d69752",toe="ae5729",water="299caa",column="cc3720",
                  rail="df461d",gate="eb5527",chain="fabb42",arm="a75728",
                  raker="d68742",finial="ffb329",pier="71351d",loft="d4924a")
    path = OUT/'kakeido.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.43,-.86],[0,17,0],122,None),
             ('interior',[1,.44,-.57],[-60,22,0],12,(2,-3)),
             ('section',[-1,0,0],[0,11,0],24,(0,-35)),
             ('joinery',[.35,.53,-1],[6,20,1.65],3.3,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,0].min(1)<-53)&(tri[:,:,0].max(1)>-67)&(y<25.4)&(y>=19)&~np.isin(roles,["kawara","taruki","fascia"])
        if i==2:
            return (tri[:,:,0].min(1)<-32)&(tri[:,:,0].max(1)>-40)
        if i==3:
            keep = np.isin(roles,['heel','toe'])&(z>1.49)&(y>=19.7)&(y<20)&(x>0)&(x<12)
            tri[roles=='toe',:,1] += .45
            return keep
        return np.ones(len(tri),bool)
    compare('kakeido',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
