"""python -m scripts.hakusan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakusan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post='b53419',paper='ffeaca',plate='ca5020',hijiki='d86428',
                  stringer='924523',tread='ffc461',panel='a02e18',rock='556451',
                  masu='ffb43d',rail='ed461d',picket='ac3018',renji='71382a')
    path = OUT/'hakusan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.48,-.68],[0,19,3],119,None),
             ('interior',[.58,.48,-1],[0,27,38],34,None),
             ('section',[1,0,0],[0,23,0],106,None),
             ('joinery',[1,.53,-.55],[1.9,1,-30],3.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>27)&(y<40)&~np.isin(roles,['paper','panel','kawara','taruki','renji','fascia'])
        if i==2:
            keep = tri[:,:,0].min(1)<.04
            tri[keep,:,0] = np.minimum(tri[keep,:,0],.04)
            return keep
        if i==3:
            keep = (z>-32)&(z<-28)&((roles=='tread')|((roles=='stringer')&(x>1)))
            tri[keep&(roles=='tread')] -= [.85,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('hakusan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
