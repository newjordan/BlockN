"""python -m scripts.bucovina_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bucovina import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='e6f3ff',gold='ffbf45',bronze='d69546',slate='345064',ash='587688',
                  pine='496676',copper='51b8a4',oak='a04622',fir='edaf66',mast='9f5129',
                  paint='1475a1',azure='2c93ae',red='bf3423',knee='e18a32',rafter='c47840')
    path = OUT/'bucovina.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.12,.57,-1],[0,16,0],82,None),
             ('interior',[.37,-.18,-1],[0,15,2],24,(2,-4.2)),
             ('section',[0,0,-1],[0,24,0],54,(2,0)),
             ('joinery',[.2,1,-1],[0,17.65,10.8],10,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            return (x*x+z*z<17**2)&(roles!='snow')
        if i==3:
            keep = np.isin(roles,['fir','oak'])&(tri[:,:,1].min(1)>17.04)&(tri[:,:,1].max(1)<17.68)&(tri[:,:,2].min(1)>5)
            tri[keep&(roles=='oak')] += [1,1,0]
            tri[keep&(roles=='fir')] -= [1,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('bucovina',tri,rgb,views,filters)


if __name__=='__main__':
    main()
