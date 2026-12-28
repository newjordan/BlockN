"""python -m scripts.woolhall_plates [--reload]"""
import sys
import numpy as np
from core.architecture import woolhall
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(oak='462920',stud='45231a',lime='fff0ca',glass='557589',lead='aab9b7',
                  crown='cf773a',peg='ffd448',tie='824328',board='dc995f',cloth='b63231',
                  clay='ac4b32',rust='833c2e',gable='eee1bf',pad='aa9984',plate='a96534')
    path = OUT/'woolhall.glb'
    if '--reload' not in sys.argv:
        export(path,woolhall.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.43,-.78],[0,8,0],89,None),
             ('interior',[.45,.35,-1],[0,8,3],32,(2,-1)),
             ('section',[0,0,-1],[0,10,0],28,(2,-.4)),
             ('joinery',[.63,.52,-1],[0,10.8,0],3.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,['clay','rust','spar','lime','glass','lead','gable'])
        if i==2:
            tri[roles=='plate',:,2] = np.clip(tri[roles=='plate',:,2],0,4)
            return (z<5)|(roles=='plate')
        if i==3:
            keep = (abs(z)<1)&np.isin(roles,['tie','crown','peg'])
            tri[keep&(roles=='crown'),:,1] += 1.2
            tri[keep&(roles=='peg'),:,2] -= 1.1
            return keep
        return np.ones(len(tri),bool)
    compare('woolhall',tri,rgb,views,filters)


if __name__=='__main__':
    main()
