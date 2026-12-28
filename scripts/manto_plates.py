"""python -m scripts.manto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.manto import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffcf62',scarlet='ff5024',lacquer='251932',rib='bf521c',arm='b24b24',
                  knuckle='ffbf33',journal='e5a740',button='ffa627',cotter='ffe965',tail='d18a32',
                  batten='502824',kurin='ffcc42',spire='ffcc42',hoju='ffcc42',hashira='a53419')
    path = OUT/'manto.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.39,-1],[0,24,0],110,None),
             ('interior',[-.5,.24,1],[32,19,-6],17,None),
             ('section',[1,0,0],[35,21,-6],35,(0,35.4)),
             ('joinery',[.78,.38,-1],[35,21.9,-6.3],2.25,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>15)&(x<38)&(z<-4)&(y>6)&(y<30)
        if i==2:
            return (x>31)&(x<39.5)&(z<3)
        if i==3:
            keep = (abs(x-35)<2)&(abs(y-21.9)<1.5)&np.isin(roles,['arm','tail','button','journal','cotter'])
            tri[roles=='cotter',:,0] += .5
            tri[roles=='button',:,2] += .28
            tri[roles=='tail',:,2] -= .13
            return keep
        return np.ones(len(tri),bool)
    compare('manto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
