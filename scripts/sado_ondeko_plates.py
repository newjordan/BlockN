"""python -m scripts.sado_ondeko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sado_ondeko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='b33722',cream='ffe5b2',gold='ffb732',ochre='d87c30',glass='77c6c7',
                  saddle="cb6638",lid="269b94",tusk="ffbd13",pivot="86553e",barrel="bf3221",
                  hide="ffe1a8",mast="ba3520",bracket="ed902e",kawara="37576e",girth="c47b31")
    path = OUT/'sado_ondeko.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.55,1],[0,15,32],238,None),
             ('interior',[.63,.47,1],[0,18,4],24,None),
             ('section',[1,0,0],[0,19,9],54,None),
             ('joinery',[1,.58,.65],[2,17.9,0],3.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(y<24)&(z<11)
        if i==2:
            return (x<.1)&(x>-15.1)
        if i==3:
            keep = (abs(x-2)<.52)&(abs(z)<1.1)&np.isin(roles,['saddle','lid','tusk','pivot'])
            tri[keep&(roles=='lid')] += [0,.92,0]
            tri[keep&(roles=='tusk')] += [.84,0,0]
            tri[keep&(roles=='pivot')] += [-.82,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('sado_ondeko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
