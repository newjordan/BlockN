"""python -m scripts.hammerbeam_plates [--reload]"""
import sys
import numpy as np
from core.architecture import hammerbeam
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hammer='ac6336',hammerpost='c88642',bow='df9f54',rose='ffd65b',shield='97261c',
                  band='eeb449',pendant='b56c39',corbel='ab9680',wind='dc9854',common='945730',
                  slate='45566a',blue='526578',lead='5c6e81',cap='497175',louvre='bb8143',
                  paving='a68a70',flag='dfcbae',ashlar='e4d2b5',buttress='c5b397',gable='dfc8ab',
                  glass='508eb1',amber='ffc667',mullion='edd6b6')
    path = OUT/'hammerbeam.glb'
    if '--reload' not in sys.argv:
        export(path,hammerbeam.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.43,-.65],[0,13,0],72,None),
             ('interior',[.25,-.3,-1],[0,14,4],26,(2,-2)),
             ('section',[0,0,-1],[0,14,0],32,(2,-.4)),
             ('joinery',[-.53,.19,-1],[7.6,12.2,0],10,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            return (abs(z)<.59)&(x>1)&~np.isin(roles,['slate','blue','lead','common'])
        if i==1:
            return abs(x)<11.81
        return np.ones(len(tri),bool)
    compare('hammerbeam',tri,rgb,views,filters)


if __name__=='__main__':
    main()
