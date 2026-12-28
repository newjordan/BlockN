"""python -m scripts.melaka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.melaka import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(atap='94422b',lace='f7bc4a',trim='ffda69',barge='e18432',panel='963e21',
                  horn='ffd95a',vent='ffcc53',spindle='dfa657',gable='b66130',post='984423',
                  step='984423',plate='249698',tongue='c37039',pasak='ffd035',king='df9357')
    path = OUT/'melaka.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.65,.48,-1],[0,13,0],89,None),
             ('interior',[-.64,.41,-1],[0,7,2],25,None),
             ('section',[-1,0,0],[0,14,0],39,None),
             ('joinery',[1,.58,-.64],[0,10.25,-11],3.5,None)]
    x,y,z = tri.reshape(-1,36,3).mean(1).T

    def filters(i):
        if i==1:
            return ((x>-10)&(abs(x)<16)&(z>-5)&(y<11)).repeat(12)
        if i==2:
            return ((x>=-.5)&(x<3)).repeat(12)
        if i==3:
            keep = ((abs(x)<1)&(abs(z+11)<1)).repeat(12)&np.isin(roles,['post','step','tongue','pasak','plate'])
            tri[keep&(roles=='pasak'),:,2] -= .64
            tri[keep&(roles=='plate'),:,1] += .5
            return keep
        return np.ones(len(tri),bool)
    compare('melaka',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
