"""python -m scripts.sazaedo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sazaedo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(gilt="ffbc40", mast="a43318", rail="ca4726", bridge="e3ac69", landing="edbd78", lath="ad7543", masu="df925a", ring="b84823")
    path = OUT/"sazaedo.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.4,-1],[0,17,0],41,None),
             ('interior',[.4,1,-1],[0,19,0],23,(2,-3)),
             ('section',[0,0,-1],[0,17.8,0],39,(2,0)),
             ('joinery',[-1,.25,-.55],[4.5,7.85,0],2.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<24)&(x*x+z*z<82)
        if i==3:
            return (abs(z)<.3)&np.isin(roles,['hashira','nuki','kusabi','tread'])&(y<9)
        return np.ones(len(tri),bool)
    compare('sazaedo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
