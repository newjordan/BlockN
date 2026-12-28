"""python -m scripts.gondar_council_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gondar_council import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(beam='b95327',fork='16aa93',drift='ffc524',gold='eca328',
                  jade='107567',amber='fbbc52',red='ac2210',post='943221',court='c59964',
                  reed='b15d2f',thatch='de9149',screen='652718',mast='862513')
    path = OUT/'gondar_council.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.41,-1],[0,18,0],125,None),
             ('interior',[-.46,-.32,-1],[13,10,8],23,None),
             ('section',[0,0,-1],[0,25,0],111,None),
             ('joinery',[.62,.48,1],[15.64,12.4,.35],4.5,None)]
    x,y,z = tri.mean(1).T
    depth = tri[:,:,2].copy()
    def filters(i):
        if i==1:
            tri[:,:,2] = depth.clip(-2,19)
            return (x>3)&(x<25)&(depth.max(1)>-2)&(depth.min(1)<19)&(y<13.43)
        if i==2:
            tri[:,:,2] = depth.clip(-2,2)
            return (depth.max(1)>-2)&(depth.min(1)<2)
        if i==3:
            tri[:,:,2] = depth
            keep = (abs(x-15.64)<1.4)&(abs(y-13)<1)&(abs(z)<1)&np.isin(roles,['beam','fork','drift'])
            tri[roles=='fork',:,1] -= 1
            tri[roles=='drift',:,2] += 1.65
            return keep
        return np.ones(len(tri),bool)
    compare('gondar_council',tri,rgb,views,filters)


if __name__=='__main__':
    main()
