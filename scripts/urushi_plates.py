"""python -m scripts.urushi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.urushi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cheek='be4620',packing='308080',peg='ffca39',spindle='da9952',arm='975124',
                  tray='e3a154',lacquer='31232a',gold='f7bf45',lid='b32616',paper='ffedc6',
                  shutter='8e2e20',hashira='ae351c',keta='aa381b')
    path = OUT/'urushi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.53,-1],[0,10,13],87,None),
             ('interior',[.34,.38,-1],[0,2.6,0],13,None),
             ('section',[-1,0,0],[0,8,13],45,(0,0)),
             ('joinery',[.65,.52,-1],[0,.65,0],2.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<10)&(z>-3.7)&(z<5)&(y<5.6)&(roles!="ishi")
        if i==3:
            keep = (abs(x)<1)&(abs(z)<1)&(abs(y-.65)<.51)&np.isin(roles,['cheek','packing','peg','spindle'])
            tri[roles=='peg',:,2] -= .55
            for s in (-1,1):
                tri[(roles=='cheek')&(s*z>0),:,2] += s*.38
            return keep
        return np.ones(len(tri),bool)
    compare('urushi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
