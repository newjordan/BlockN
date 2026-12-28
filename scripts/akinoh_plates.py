"""python -m scripts.akinoh_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akinoh import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffae27',post='bd3014',paper='ffecc6',plate='bd4e22',hijiki='cd4821',
                  bay="327888",jar="d75929",stub="8e451d",key="ffcc22",sill="da9247",cedar="ffdb98",pine="246244",rail="e73712",walk="cf9354",masu="f7a337")
    path = OUT/'akinoh.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.96,1],[-17,2,0],102,None),
             ('interior',[-.44,.34,-1],[0,2,0],21,None),
             ('section',[-1,0,0],[0,4,0],26,(0,-.01)),
             ('joinery',[.66,.74,-1],[0,-1,0],3.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<6.4)&(abs(z)<6.4)&(y<6.46)&(y>=-.13)&~np.isin(roles,["walk","kawara","rail","masu","makito","hijiki","spring"])
        if i==2:
            return (abs(x)<6.4)&(abs(z)<10)
        if i==3:
            keep = (abs(x)<1)&(abs(z)<.65)&np.isin(roles,['stub','jar','key','sill'])
            tri[keep&(roles=='key')] += [0,0,.75]
            tri[keep&(roles=='jar')] += [0,1.42,0]
            return keep
        return np.ones(len(tri),bool)
    compare('akinoh',tri,rgb,views,filters)


if __name__=='__main__':
    main()
