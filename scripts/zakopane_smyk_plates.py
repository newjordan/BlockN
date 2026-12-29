"""python -m scripts.zakopane_smyk_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zakopane_smyk import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(floor='ad815e',ray='ffcc73',glass='923421',sun='e79732',petal='753520',
                  scissor='b35b31',saddle='da964c',sole='862320',rider='eb4922',king='523124',
                  collar='ffc775',pipe='eab65c',deck='d7904b',spindle='d56026',blade='c48446')
    path = OUT/'zakopane_smyk.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.58,-1],[0,16,0],197,None),
             ('interior',[.32,.28,-1],[0,24,20],61,(2,7)),
             ('section',[0,0,-1],[0,22,0],50,None),
             ('joinery',[.66,.31,-1],[0,38,0],7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<11.8)&~np.isin(roles,['kawara','floor'])
        if i==2:
            return (abs(x)<12)&(abs(z)<1.2)&(roles!='floor')
        if i==3:
            keep = (abs(x)<11)&(abs(z)<.5)&np.isin(roles,['scissor','saddle','sole','rider','collar'])
            for name,dx,dy in [('sole',-1,.35),('rider',1,1.06),('collar',0,1.72)]:
                tri[keep&(roles==name)] += [dx,dy,0]
            return keep
        return np.ones(len(x),bool)
    compare('zakopane_smyk',tri,rgb,views,filters)


if __name__=='__main__':
    main()
