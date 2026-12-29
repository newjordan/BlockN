"""python -m scripts.salzkammergut_plates [--reload]"""
import sys
import numpy as np
from core.architecture.salzkammergut import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='57979f',fir='d99757',red='933f29',shake='43667a',slate='527989',
                  copper='238f83',gold='ffc651',sling='e29143',pier='a34726',key='19afac',
                  amber='ffe594',pew='dd8645',web='c78142',king='e0a362',rib='913d24')
    path = OUT/'salzkammergut.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.72,.52,-1],[0,14,-4],119,None),
             ('interior',[.33,.31,-1],[0,11,6],32,(2,-1)),
             ('section',[0,0,-1],[0,19,0],74,(2,-.4)),
             ('joinery',[.65,.55,-1],[-10,13.5,0],5.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (np.abs(tri[:,:,0]).max(1)<11.6)&(tri[:,:,2].max(1)<37)&(tri[:,:,1].min(1)>=0)&~np.isin(roles,['shake','slate','gold','copper'])
        if i==2:
            return (z<4)&(roles!='lake')
        if i==3:
            keep = (x>-11.3)&(x<-4)&(abs(z)<1)&np.isin(roles,['sling','pier','key'])
            for s in (-1,1):
                tri[keep&(roles=='sling')&(s*z>0)] += [1.45,0,s*.82]
            tri[keep&(roles=='key')] += [-.64,0,-.8]
            return keep
        return np.ones(len(tri),bool)
    compare('salzkammergut',tri,rgb,views,filters)


if __name__=='__main__':
    main()
