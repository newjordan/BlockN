"""python -m scripts.paro_range_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paro_range import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(grip='b94a21',root='ffc452',drift='259fa8',jade='138880',gold='ffc347',
                  vermilion='bd3118',shake='34485a',lawn='758856',seat='d98744',mast='952c16',
                  cord='ffe6a5',brace='f29c32',tie='88241a')
    path = OUT/'paro_range.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.57,.48,-1],[0,16,0],154,None),
             ('interior',[-1,.33,-.49],[16,12,0],25,None),
             ('section',[0,0,-1],[0,14,0],67,None),
             ('joinery',[.69,.35,-1],[11,12,0],3.8,None)]
    x,y,z = tri.mean(1).T
    depth = tri[:,:,2].copy()
    def filters(i):
        if i==1:
            tri[:,:,2] = depth.clip(-3,13)
            return (x>9)&(depth.max(1)>-3)&(depth.min(1)<13)&(y<23)&(roles!="shake")
        if i==2:
            tri[:,:,2] = depth.clip(-3,3)
            return (depth.max(1)>-3)&(depth.min(1)<3)&(roles!="shake")
        if i==3:
            tri[:,:,2] = depth
            keep = (x>9)&(x<12)&(abs(z)<1)&np.isin(roles,['grip','root','drift'])
            tri[roles=='root',:,2] -= 1.12
            tri[roles=='drift',:,0] += 1.07
            return keep
        return np.ones(len(tri),bool)
    compare('paro_range',tri,rgb,views,filters)


if __name__=='__main__':
    main()
