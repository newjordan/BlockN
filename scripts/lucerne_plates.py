"""python -m scripts.lucerne_plates [--reload]"""
import sys
import numpy as np
from core.architecture.lucerne import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc943',red='c22c20',azure='22507a',hook='d18a46',counter='94461c',
                  drift='ffc43b',kawara='a94b30',pale='daaa77',post='513025',rafter='924428')
    path = OUT/'lucerne.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.53,-.74],[0,11,0],106,None),
             ('interior',[1,.12,-.36],[0,6,0],16,None),
             ('section',[1,0,0],[0,.5,0],24,None),
             ('joinery',[.38,.44,-1],[0,.55,-4],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ((tri[:,:,0].max(1)<.25)|((roles=="board")&(x<8)))&(x>-22)&(y>1.42)
        if i==2:
            return (abs(x-8)<1.95)&(abs(z)<6)
        if i==3:
            keep = (abs(x)<6)&(z<-3)&np.isin(roles,['hook','counter','drift'])
            tri[roles=='hook',:,1] -= .42
            tri[roles=='counter',:,1] += .42
            tri[roles=='drift',:,2] -= 1.1
            return keep
        return np.ones(len(tri),bool)
    compare('lucerne',tri,rgb,views,filters)


if __name__=='__main__':
    main()
