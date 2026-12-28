"""python -m scripts.kartli_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kartli import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast='a74228',court='697356',bed='cd692d',lock='ffd283',band='ffc554',
                  plank='c08258',screen='422d27',carving='ffe5a8',kawara='326664',rail='cb4623')
    path = OUT/'kartli.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.62,-1],[0,7,0],74,None),
             ('interior',[.24,-.82,-1],[0,14,0],30,(2,-6)),
             ('section',[0,0,-1],[0,11,0],28,(2,0)),
             ('joinery',[1,.7,-.7],[9,14,-9],4.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12)&(y>7)&(roles!='kawara')
        if i==2:
            return (abs(x)<12)
        if i==3:
            keep = (y>=13)&(y<=14)&(tri[:,:,0].max(1)>8)&(tri[:,:,2].min(1)<-8)&np.isin(roles,['lock','bed'])
            tri[keep&(roles=='lock')] += [0,1.1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kartli',tri,rgb,views,filters)


if __name__=='__main__':
    main()
