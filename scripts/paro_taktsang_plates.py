"""python -m scripts.paro_taktsang_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paro_taktsang import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gilt='e7a23b',amber='bc7027',cedar='994a30',pine='945233',root='ce692b',hook='bb3021',drift='f7b649',
                  jade='216557',sea='29887b',gold='ffc447',red='b33321',
                  blue='1b5081',copper='bf753e')
    name = 'paro_taktsang'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.55,.42,1],[0,11,0],176,None),
             ('interior',[.55,.43,1],[4,23,-1],22,(0,0)),
             ('section',[-1,.11,.32], [0,31,0],54,(0,-.1)),
             ('joinery',[1,.53,.45],[0,15.5,-1],12,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='hook'] += [0,1.6,0]
            tri[r=='drift'] += [2,.75,0]
            return np.isin(r,['root','hook','drift'])&(abs(x)<.8)&(y>=14)&(y<=15)
        if i==1:
            return (abs(x)<10)&(z<8)&(tri[:,:,1].max(1)<=26.001)&(tri[:,:,1].min(1)>=19.999)
        if i==2:
            return (abs(x)<9.99)&(z<5.01)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
