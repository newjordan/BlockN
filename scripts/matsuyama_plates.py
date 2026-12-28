"""python -m scripts.matsuyama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsuyama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(earth='908268', summit='81775e', downhill='b75a28', uphill='eba960',
                  butterfly='ffcd44', flashing='465466', deck='cf995c', pad='969082')
    path = OUT/'matsuyama.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.51,-.65],[65,17,0],114,None),
             ('interior',[-1,.59,-.65],[44,14,0],16,None),
             ('section',[0,0,-1],[64,20,0],148,(2,0)),
             ('joinery',[-.55,.42,-1],[54,13.67,-8],2.45,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>37)&(x<51)&(abs(z)<5.01)&(y<18.8)&( (roles!='plate') | (y>17) )&~np.isin(roles,['plaster','rafter','kawara','renji','sill','ridge','tread','earth','ishi'])
        if i==3:
            tri[roles=='butterfly',:,2] -= .76
            tri[roles=='uphill',:,0] += .27
            return (abs(x-54)<1)&(z<0)&np.isin(roles,['uphill','downhill','butterfly'])
        return np.ones(len(tri),bool)
    compare('matsuyama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
