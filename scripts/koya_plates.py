"""python -m scripts.koya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.koya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffa226',silk='fff2bc',foot='c45821',rib='733613',screen='ffebca',
                  finial='fab836',hipcap='859094',post='af361d',bracket='d78e34',chord='b82b15',
                  hanger='bc683b',sole='19bdaf',draw='ffbc23',girder='dfa365',plinth='928479')
    path = OUT/'koya.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.19,.31,1],[0,15,0],49,None),
             ('interior',[.38,.49,1],[0,9,0],32,None),
             ('section',[1,0,0],[0,16,0],49,None),
             ('joinery',[1,.46,.66],[14.5,15,0],3.3,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return np.isin(roles,['board','altar','cord','rib','foot','silk','amber','hood','chord','hanger','post','ishi']) & ((z<4)|(roles!='post'))
        if i==2:
            return (x<.3)&(x>-6)
        if i==3:
            keep = (abs(x-14.5)<.77)&(abs(z)<1)&np.isin(roles,['girder','hanger','sole','draw'])
            tri[keep&(roles=='sole')] += [0,.21,1.05]
            tri[keep&(roles=='draw')] += [0,.48,-.88]
            tri[keep&(roles=='girder')] -= [0,.45,0]
            return keep
        return np.ones(len(tri),bool)
    compare('koya',tri,rgb,views,filters)


if __name__=='__main__':
    main()
