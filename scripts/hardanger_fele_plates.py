"""python -m scripts.hardanger_fele_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hardanger_fele import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffb435',red='d63117',barge='b64020',slate='223042',pine='475662',
                  stem='98351c',prong='bf6231',oak='ff961b',birch='ffda80',tongue='4a2720',tie='8d4120')
    path = OUT/'hardanger_fele.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.55,-1],[0,13,0],132,None),
             ('interior',[.43,.37,-1],[0,26,-21],23,None),
             ('section',[0,.04,-1],[0,16,0],41,(2,0)),
             ('joinery',[.31,.53,-1],[6,22,-32],5.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<8)&(z>-26)&(roles!='purlin')&~np.isin(roles,['pine','slate','rafter','barge','ridge'])
        if i==2:
            return (abs(x)<8)&(z<3)&~np.isin(roles,['rafter','brace','purlin'])
        if i==3:
            keep = (abs(x-6)<.6)&(z<-31)&np.isin(roles,['stem','prong','oak','birch','tongue'])
            for r,d in [('tongue',[0,1,0]),('oak',[1.45,.82,0]),('birch',[-1.45,.24,0])]:
                tri[keep&(roles==r)] += d
            tri[keep&(roles=='prong')&(z<-32),:,2] -= 1.2
            return keep
        return np.ones(len(tri),bool)
    compare('hardanger_fele',tri,rgb,views,filters)


if __name__=='__main__':
    main()
