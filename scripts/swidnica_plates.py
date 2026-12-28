"""python -m scripts.swidnica_plates [--reload]"""
import sys
import numpy as np
from core.architecture.swidnica import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(ground='777764',copper='3d9889',gold='ffcc52',glass='397589',belt='432325',
                  blue='224084',wine='a12729',lap='c17a42',red='d42c15',amber='ffcc35',
                  pin='fcad32',queen='88392b',post='69312b',kawara='5d5665')
    path = OUT/'swidnica.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.44,-1],[0,25,0],94,None),
             ('interior',[.32,.22,-1],[0,11,22],31,None),
             ('section',[0,0,-1],[0,16,22],39,None),
             ('joinery',[.42,.68,-1],[0,20.5,22],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>14.4)&(y<21.01)&~np.isin(roles,["kawara","principal","purlin","brace","queen"])&(roles!='ground')
        if i==2:
            return (tri[:,:,2].max(1)>21)&(tri[:,:,2].min(1)<23)&(roles!='ground')
        if i==3:
            keep = (abs(z-22)<1)&np.isin(roles,['lap','amber','red'])
            high = np.zeros(len(tri),bool)
            ids = np.flatnonzero(keep&(roles=="lap"))
            for half in np.split(ids,2):
                high[half] = x[half].mean()>0
            tri[roles=='lap',:,0] = tri[roles=='lap',:,0].clip(-2.2,2.2)
            tri[high,:,1] += .83
            tri[(roles=='lap')&~high,:,1] -= .83
            tri[roles=='amber',:,2] -= 1.05
            tri[roles=='red',:,2] += 1.05
            return keep
        return np.ones(len(tri),bool)
    compare('swidnica',tri,rgb,views,filters)


if __name__=='__main__':
    main()
