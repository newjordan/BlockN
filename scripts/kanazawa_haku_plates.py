"""python -m scripts.kanazawa_haku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_haku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sun='eb4021',leaf='ffcc45',foil='ffea86',indigo='274569',snow='fffced',
                  water='449995',pine='136258',east='de8d36',west='bf3824',journal='2da49b',
                  sill='9c5128',foot='339d92',key='ffba31',column='b12718',light='ffcc74',
                  kawara='21475c',stile='48231f',kurin='ffbd37',spire='ffcc31')
    path = OUT/'kanazawa_haku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.58,-1],[0,13,0],156,None),
             ('interior',[.35,.28,-1],[0,7,-52],47,None),
             ('section',[1,0,0],[0,14,-51],34,None),
             ('joinery',[.6,.45,-1],[0,1.55,-54],4.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<22)&(z<-42)&(y<15)&((z>-57)|(y<0))
        if i==2:
            return (tri[:,:,0].min(1)<3.9)&(tri[:,:,0].max(1)>-3.9)&(z<-39)
        if i==3:
            keep = (abs(x)<1.1)&(abs(z+54)<1)&((y<3)|(roles=="journal"))&np.isin(roles,['journal','east','west','key','foot','sill'])
            tri[keep&(roles=='key')] += [1.1,0,0]
            tri[keep&(roles=='west')] -= [.45,0,0]
            tri[keep&(roles=='east')] += [.45,0,0]
            tri[keep&np.isin(roles,['journal','west','east','foot'])] += [0,1.1,0]
            return keep
        return np.ones(len(x),bool)
    compare('kanazawa_haku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
