"""python -m scripts.krumlov_fly_plates [--reload]"""
import sys
import numpy as np
from core.architecture.krumlov_fly import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(arbor='d49858',feather='f03523',shell='279795',lower='185473',
                  copper='258885',seam='164850',gold='ffbb40',cream='ffe5bd',
                  wine='aa142b',lake='237699',window='264156',seat='b62a32',
                  lantern='f5bb68',column='efba6a',bush='ebb340')
    path = OUT/'krumlov_fly.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.62,1],[0,21,1],169,None),
             ('interior',[.67,.82,-1],[0,7,14],40,None),
             ('section',[1,.03,.02],[0,30,5],69,None),
             ('joinery',[1,.48,.54],[7,37,9],5.8,None)]
    original = tri.copy()
    x,y,z = tri.mean(1).T
    def filters(i):
        tri[:] = original
        if i==1:
            keep = (abs(x)<14)&(tri[:,:,1].min(1)<17)&(tri[:,:,2].max(1)>5)&((x<10.4)|(z>13)|(roles=="board"))
            tri[keep,:,1] = np.minimum(tri[keep,:,1],17)
            tri[keep,:,2] = np.maximum(tri[keep,:,2],5)
            return keep
        if i==2:
            keep = (tri[:,:,0].min(1)<.2)&(x>-14)
            tri[keep,:,0] = np.minimum(tri[keep,:,0],.2)
            return keep
        if i==3:
            keep = ((x>3)|np.isin(roles,["arbor","feather"]))&(x<11)&(abs(z-9)<1)&np.isin(roles,['arbor','feather','shell','lower'])
            tri[keep&(roles=='shell')] += [0,1,0]
            tri[keep&(roles=='lower')] -= [0,.9,0]
            tri[keep&(roles=='feather')&(y>37)] += [0,.5,0]
            return keep
        return np.ones(len(x),bool)
    compare('krumlov_fly',tri,rgb,views,filters)


if __name__=='__main__':
    main()
