"""python -m scripts.bregenz_welle_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bregenz_welle import members, PITCH
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='316982',blue='234578',jade='189e97',gold='ffbc45',pipe='ffda75',
                  seat='b63922',back='eb5935',bank='693e30',rib='dc792c',web='ffbe71',
                  diagonal='bd4818',chord='ae5622',post='c26c32',race='a95a2d',blade='219c97',
                  axle='ff9421',wheel='f1b452',journal='ee6923',button='813024',stop='ba3922')
    path = OUT/'bregenz_welle.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    z0 = 1-256*PITCH
    views = [('exterior',[.36,.52,-1],[0,9,-7],143,None),
             ('interior',[.68,.29,-1],[0,14,1],43,None),
             ('section',[0,0,-1],[0,15,0],38,None),
             ('joinery',[.68,.45,-1],[9,.34,z0],4.2,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<12)&(z>-6)&~np.isin(roles,['jade','blue','gold','lake'])
        if i==2:
            return (abs(x)<12)&(((z>=0)&(z<3))|np.isin(roles,['race','sill','plinth','chord','eave']))
        if i==3:
            keep = (abs(x-9)<1)&(abs(z-z0)<1)&(y>0)&(y<1.4)
            for role,d in [('wheel',.45),('button',.75)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += np.sign(x[mask,None]-9)*d
            tri[keep&(roles=='blade'),:,1] += .55
            tri[np.isin(roles,['race','stop'])&(abs(x-9)<1),:,1] -= 1.24
            return keep|((roles=='race')&(abs(x-9)<1))
        return np.ones(len(x),bool)
    compare('bregenz_welle',tri,rgb,views,filters)


if __name__=='__main__':
    main()
