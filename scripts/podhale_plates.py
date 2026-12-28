"""python -m scripts.podhale_plates [--reload]"""
import sys
import numpy as np
from core.architecture.podhale import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(meadow='849573',gable='b95e32',ray='ffd18a',sun='ffac23',copper='3b9993',
                  larch='79665c',deck='e6ac68',post='ad5029',spindle='ffbb66',tie='e7a04b',
                  drop='aa4022',cotter='ffcd45',plate='297977',horn='33938d',lap='ff9037',
                  ear='bf4926',rafter='c4884e',scissor='be562e',bearer='d7944d')
    path = OUT/'podhale.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.62,1],[0,9,-15],188,None),
             ('interior',[.34,.46,1],[0,6,5],31,None),
             ('section',[0,0,1],[0,18,0],40,None),
             ('joinery',[.7,.62,1],[10,10.4,2],5.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<14)&(z<12)&(z>-18)&np.isin(roles,["board","post","deck","cotter","drop","ear","tie","lap","horn","plate","bearer","spindle","rail","brace"])
        if i==2:
            return (abs(x)<15)&(z<4)&(z>-4)&(roles!='meadow')
        if i==3:
            keep = (x>6)&(x<13)&(z>0)&(z<4)&np.isin(roles,['plate','horn','tie','lap','cotter','ear','drop'])&(y>5)&((roles!="cotter") | (y>10))
            tri[keep,:,0] = np.maximum(tri[keep,:,0],7.8)
            tri[keep,:,1] = np.maximum(tri[keep,:,1],8.6)
            tri[keep&np.isin(roles,['plate','horn']),:,1] -= .85
            tri[keep&(roles=='cotter'),:,2] += 1.2
            return keep
        return np.ones(len(tri),bool)
    compare('podhale',tri,rgb,views,filters)


if __name__=='__main__':
    main()
