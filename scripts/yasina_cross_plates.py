"""python -m scripts.yasina_cross_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yasina_cross import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lower="b95825",upper="dc883b",lock="ffdb48",gold="ffbc53",mast="883720",
                  copper="45a395",log="904723",pine="af602d",shale="283752",ash="43516a",cross="ffda54")
    name = 'yasina_cross'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.68,.45,-1],[0,21,0],68,None),
             ('interior',[.5,.34,-1],[0,10,15],26,(2,8)),
             ('section',[0,0,-1],[0,27,0],61,(2,0)),
             ('joinery',[1,.63,-.37],[8.95,13,0],4.3,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return tri[:,:,2].max(1)>8
        if i==2:
            return (tri[:,:,2].max(1)>0)&(tri[:,:,2].min(1)<9)
        if i==3:
            keep = (x>7.9)&(x<9)&(abs(z)<3.8)&(y<13)&np.isin(roles,['lower','upper','lock'])
            tri[roles=='upper',:,1] += .98
            tri[roles=='lock',:,0] += 1.33
            tri[roles=='lock',:,1] += .42
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
