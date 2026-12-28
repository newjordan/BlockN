"""python -m scripts.suimon_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suimon import members, AXIS
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tablet='211c26',tiger='ffcb47',stripe='201720',lacquer='322d33',
                  kawara='467775',cap='315655',bank='80796c',river='43839b',
                  cog='d88c42',dog='ffce37',rack='a43121',lug='e8b664',leaf='b34825',
                  strap='343543',guide='d29953',arbor='763926',journal='353138')
    path = OUT/'suimon.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.43,-1],[0,15,21],110,None),
             ('interior',[-.6,.69,-1],[15,9,4],21,None),
             ('section',[0,0,-1],[0,8,0],64,(2,4)),
             ('joinery',[.55,.35,-1],[-6+AXIS,3.5,-.5],4.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<11)&(z>1.65)&(y>5.9)&(y<10.6)&(x>2)&~np.isin(roles,['plaster','renji'])
        if i==2:
            return (z<12)&~np.isin(roles,['river','bank'])
        if i==3:
            tri[roles=='dog',:,0] += 1.1
            tri[roles=='dog',:,2] -= .7
            return (x<0)&np.isin(roles,['cog','rack','lug','dog','arbor','stop','journal'])
        return np.ones(len(tri),bool)
    compare('suimon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
