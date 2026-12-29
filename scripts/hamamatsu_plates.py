"""python -m scripts.hamamatsu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hamamatsu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lower='a64f26',upper='ce7942',tongue='178779',tusk='ffbb27',mast='993c24',
                  jade='16747a',vermilion='ac2921',sun='ffac26',paper='fff6db',gold='ec9124',
                  indigo='193359',bridle='e2a451',bench='eda757',stem='ae4122',batten='cc7532')
    path = OUT/'hamamatsu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.95,1],[-6,22,15],276,None),
             ('interior',[.48,.55,1],[0,17,0],52,None),
             ('section',[0,0,1],[0,20,0],47,None),
             ('joinery',[.55,.66,1],[0,26.5,0],8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<16)&(abs(tri[:,:,2]).max(1)<15.1)&(y<31)&~((x>10)&(roles=='mast')&(z>0))
        if i==2:
            return (abs(x)<16)&(abs(z)<3.01)
        if i==3:
            keep = (abs(x)<3)&(abs(z)<3)&np.isin(roles,['lower','upper','tongue','tusk'])
            tri[keep&(roles=='upper')] += [0,1.4,0]
            tri[keep&(roles=='lower')] -= [0,.8,0]
            tri[keep&(roles=='tusk')] += [0,2.92,0]
            rgb[keep] *= 1.25
            return keep
        return np.ones(len(x),bool)
    compare('hamamatsu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
