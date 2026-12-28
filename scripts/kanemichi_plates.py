"""python -m scripts.kanemichi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import kanemichi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(silk='ffb934',gilt='ffd55e',rail='de3614',newel='c42d12',bed='695948',
                  track='bd6335',stop='eb9532',runner='f7ae59',raft='d07b39',bronze='408576',
                  boss='ddac49',rib='98ac75',stud='ffd451',brake='be5321',strap='ec993e',
                  cotter='ffd334',lightbar='ce3016',hashira='ba381a',deck='d88244')
    path = OUT/'kanemichi.glb'
    if '--reload' not in sys.argv:
        export(path,kanemichi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.37,-1],[0,44,58],146,None),
             ('interior',[.47,.56,-1],[0,69,96],36,None),
             ('section',[-1,.08,-.16],[-9,22,24],14,(0,-9.1)),
             ('joinery',[.53,.51,-1],[0,.5,0],8.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<16)&(z>89)&(y>=60)&(tri[:,:,1].max(1)<76.2)&(roles!='kawara')
        if i==2:
            return (x<-5)&(x>-14)&(z<36)&~np.isin(roles,['bed','ishi'])
        if i==3:
            keep = (x<0)&np.isin(roles,['cotter','brake','strap'])
            tri[:] -= [-9,18,24]
            tri[:,:,1:] = tri[:,:,1:] @ [[.8,.6],[-.6,.8]]
            mask = roles=='strap'
            tri[mask,:,2] += np.sign(tri[mask,:,2].mean(1))[:,None]*.84
            tri[roles=='cotter',:,2] -= 2.65
            return keep
        return np.ones(len(tri),bool)
    compare('kanemichi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
