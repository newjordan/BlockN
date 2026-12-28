"""python -m scripts.otaru_yuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otaru_yuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(socket='a33420',slide='e8a257',ochre='ffbd16',jade='14b8ae',gold='f39c28',
                  lattice='8e2514',snow='e1f4ff',seam='507391',mast='a52a18',paper='ffda76',
                  rib='d0431c',rail='a53714',tie='93451f')
    path = OUT/'otaru_yuki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.45,-1],[0,25,0],99,None),
             ('interior',[.42,.27,-1],[24,18,4],19,None),
             ('section',[0,0,-1],[0,30,0],71,None),
             ('joinery',[.53,.45,-1],[29.35,3.6,0],3.65,None)]
    x,y,z = tri.mean(1).T
    depth = tri[:,:,2].copy()
    def filters(i):
        if i==1:
            tri[:,:,2] = depth.clip(-1,16)
            return (x>14)&(depth.max(1)>-1)&(depth.min(1)<16)&(y>11.6)&(y<23.95)&((roles!='rib')|(y>18))&((roles!='tread')|(y<17))&~np.isin(roles,['snow','seam'])
        if i==2:
            tri[:,:,2] = depth.clip(-2,2)
            return (depth.max(1)>-2)&(depth.min(1)<2)
        if i==3:
            tri[:,:,2] = depth
            keep = (x>27)&(abs(y-3.6)<1)&(abs(z)<1)&np.isin(roles,['socket','slide','ochre','jade'])
            tri[roles=='slide',:,0] += .66
            tri[roles=='ochre',:,2] += 1.36
            tri[roles=='jade',:,2] -= 1.36
            return keep
        return np.ones(len(tri),bool)
    compare('otaru_yuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
