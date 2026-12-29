"""python -m scripts.pagaruyung_panen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.pagaruyung_panen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(stilt='943e21',outrigger='ec952f',cotter='ffda36',red='bf251d',ivory='fff1c6',
                  palm='483939',char='211e29',reed='65514a',gold='f6ad21',rice='ffdf95',
                  floor='c58347',bench='995135',court='527763',spar='dc8833',pad='857673')
    name = 'pagaruyung_panen'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.32,.72,-1],[0,17,0],143,None),
             ('interior',[.34,.53,-1],[0,13,51],24,(2,48)),
             ('section',[-1,0,0],[0,22,51],49,(0,0)),
             ('joinery',[1,.52,-.21],[5.2,8.32,47.1],7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            for s in (-1,1):
                tri[(r=='cotter')&((z-47.1)*s>0),:,1] += s*2
                tri[(r=="cotter")&((z-47.1)*s>0),:,2] += s*.74
            return (abs(x-5.2)<1)&((abs(z-47.1)<2)&np.isin(r,["stilt","cotter"]) | ((r=="outrigger")&(abs(z-51)<7)))
        if i==1:
            return (abs(x)<12)&(z<61)&(y<19)&~np.isin(r,["court","pad","knee","rail","rung"])
        if i==2:
            return (abs(x)<14)&(z>34)&(r!='court')
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
