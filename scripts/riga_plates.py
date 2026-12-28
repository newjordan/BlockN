"""python -m scripts.riga_plates [--reload]"""
import sys
import numpy as np
from core.architecture.riga import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='528d97',kawara='398883',drive='ffb42b',hook='ac481e',
                  heel='cf813b',fan='ffcd75',amber='f3ad28',strake='e39743',
                  rib='d88042',brace='c1592e',king='ed9945',belt='c64523')
    path = OUT/'riga.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    assert (roles=='drive').sum()==28*12
    views = [('exterior',[1,.74,-.8],[0,6,0],117,None),
             ('interior',[1,.32,-.42],[20,10,-16],35,None),
             ('section',[1,0,0],[0,11,-16],32,(0,0)),
             ('joinery',[.52,.62,-1],[0,21.5,-16],5,None)]

    # Select whole members, not individual triangle centroids.
    centers = tri.mean(1)
    for role in np.unique(roles):
        mask = roles==role
        n = 28 if role in ("heel","hook") else 12
        centers[mask] = centers[mask].reshape(-1,n,3).mean(1).repeat(n,axis=0)

    def filters(i):
        x,y,z = centers.T
        if i==1:
            return (x<29)&(x>1)&(z<0)&(z>-24)&(y>0)&(roles!='kawara')
        if i==2:
            return (x<3)&(z<0)&(roles!='water')
        if i==3:
            keep = (z<0)&np.isin(roles,['hook','heel','drive'])&(abs(x)<5)
            tri[keep&(roles=='hook'),:,1] += .85
            for s in (-1,1):
                tri[keep&(roles=='drive')&(s*x>0),:,2] -= s*.94
            return keep
        return np.ones(len(tri),bool)
    compare('riga',tri,rgb,views,filters)


if __name__=='__main__':
    main()
