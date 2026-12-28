"""python -m scripts.banjarmasin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.banjarmasin import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(kawara='22685f',gold='ffc239',mat='984231',border='f7cf6a',panel='d69340',
                  louvre='f4ce84',rail='da923e',lash='aa6037',tongue='198d88',float='47352c')
    path = OUT/'banjarmasin.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.43,1],[0,11,0],71,None),
             ('interior',[.41,.58,1],[0,6,-4],41,None),
             ('section',[0,0,1],[0,14,0],43,None),
             ('joinery',[.46,.75,1],[2,.3,19],5.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y>.599)&(z<8.001)&(abs(x)<15.99)&(y<16)&~np.isin(roles,['kawara','rafter','fascia'])
        if i==2:
            return (z<.25)&(abs(x)<20)
        if i==3:
            keep = ((tri[:,:,0].min(1)>-.001)&(tri[:,:,0].max(1)<4.001))&(z>18)&np.isin(roles,['lash','tongue','kusabi'])
            tri[keep&(roles=='lash')&(x>2)] += [.65,0,0]
            tri[keep&(roles=='lash')&(x<2)] -= [.65,0,0]
            tri[keep&(roles=='tongue')] += [0,.84,-.25]
            tri[keep&(roles=='kusabi')] -= [0,.84,-.25]
            return keep
        return np.ones(len(tri),bool)
    compare('banjarmasin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
