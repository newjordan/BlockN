"""python -m scripts.barsana_pod_plates [--reload]"""
import sys
import numpy as np
from core.architecture.barsana_pod import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hill='617656',foot='9b9084',slate='374860',ash='50647a',cross='ffd35a',
                  copper='50a598',shaft='8a4730',arcade='e6994e',pale='f8bd74',pin='ffd130',
                  rise='e99842',fall='ac4420',water='398192',chord='a45c2d',spandrel='cb8040',rafter='c87943',mast='91311b',tie='c07938')
    path = OUT/'barsana_pod.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.32,-1],[0,2,0],139,None),
             ('interior',[-1,.42,-.61],[0,4,0],24,(0,-8)),
             ('section',[-1,0,0],[0,1,0],19,(0,0)),
             ('joinery',[1.45,-.3,-1],[2,-5, -4.5],4.3,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(y>-.18)&~np.isin(roles,['slate','ash','copper'])
        if i==2:
            return (tri[:,:,0].min(1)<4.3)&(tri[:,:,0].max(1)>0)
        if i==3:
            keep = (x>0)&(x<4)&(z<-4)&np.isin(roles,['rise','fall','pin'])
            tri[roles=='fall',:,2] += .94
            tri[roles=='pin',:,2] -= .94
            return keep
        return np.ones(len(x),bool)
    compare('barsana_pod',tri,rgb,views,filters)


if __name__=='__main__':
    main()
