"""python -m scripts.yamahoko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yamahoko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(hemp="f2ce81", gilt="ffc340", silk="fff3ce", jade="007668", purple="703466", indigo="203865", scarlet="b62022", rail="df361b", lantern="ffae45", yard="b6a895", felloe="46231c")
    path = OUT/"yamahoko.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.42,-1],[0,8,-4],59,None),
             ('interior',[-.55,.68,-1],[0,6,-2],43,None),
             ('section',[1,0,0],[0,9,-5],37,(0,0)),
             ('joinery',[1,.65,-1],[1.18,1.5,-17],1.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<14.5)&(x>-19.9)
        if i==2:
            return (abs(x)<10)|(roles=="yard")
        if i==3:
            return np.isin(roles,['runner','bolster','hemp','axle'])&(z<-13)
        return np.ones(len(tri),bool)
    compare('yamahoko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
