"""python -m scripts.daisho_plates [--reload]"""
import sys
import numpy as np
from core.architecture.daisho import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(bronze='42736a', boss='b69549', target='d59337', eye='47857d',
                  bridge='b05532', key='ffba32', fork="d35724", sashihijiki="ffb655", shoe="ac321a", paving="b3a99a", skirt='472b24', log='b98043',
                  loop='ffe2a0', sling='ffe2a0', rail='b5351b', makito='dc6030')
    path = OUT/'daisho.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.56,-.85],[0,10,-22],79,None),
             ('interior',[.34,.19,-1],[3,13,0],20,(2,-3)),
             ('section',[0,0,-1],[0,13,0],39,(2,0)),
             ('joinery',[1,.42,-.5],[2.5,16,-5.8],7,None)]

    def filters(i):
        if i==1:
            return ~np.isin(roles,["fill","ishi"])
        if i==3:
            x,y,z = tri.mean(1).T
            keep = (abs(x-2.5)<1)&(z<0)&np.isin(roles,['hashira','shoe','fork','sashihijiki'])
            tri[roles=='fork',:,1] += .48
            tri[roles=='sashihijiki'] += [1.1,-1.3,0]
            return keep
        return np.ones(len(tri),bool)
    compare('daisho',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
