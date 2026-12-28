"""python -m scripts.yoshimizu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yoshimizu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post='ba3419',paper='fff1cb',plate='ca5020',hijiki='d86428',
                  heel='a34219',toe='e69946',drift='ffcb26',panel='94251b',rock='52654d',
                  masu='ffb43d',rail='ed461d',picket='ac3018',renji='71382a',dais='bd2316')
    path = OUT/'yoshimizu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.52,-.85],[0,13,4],132,None),
             ('interior',[.53,.42,-1],[0,23,48],28,None),
             ('section',[-1,0,0],[9,13,0],119,(0,9.01)),
             ('joinery',[1,.36,-.44],[9.4,2.45,-32],5.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>42)&(y<32)&(abs(x)<13)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==3:
            keep = (abs(x-9)<.5)&(z<-20)&np.isin(roles,['heel','toe','drift'])
            tri[keep&(roles=='drift')] += [1.35,0,0]
            tri[keep&(roles=='toe')] += [0,.65,0]
            return keep
        return np.ones(len(tri),bool)
    compare('yoshimizu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
