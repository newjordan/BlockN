"""python -m scripts.zuraw_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zuraw import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='255469',kawara='b44525',gable='dca05a',post='4f3026',belt='472919',
                  flag='c42417',gilt='ffd254',window='283741',oak='97603c',lath='e8b569',
                  tread='d09051',cleat='7b3422',spoke='b65127',felloe='922e1b',rope='f3cc84',
                  dog='ef4322',tooth='d88e39',shaft='964023',barrel='d39252',feather='14b697')
    path = OUT/'zuraw.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.4,-1],[0,19,-3],68,None),
             ('interior',[.73,.36,-1],[0,24,-9],18,None),
             ('section',[-1,0,0],[0,20,-4],48,(0,0)),
             ('joinery',[1,.6,-.68],[0,24.55,-9],8.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<7.3)&(y<30)&(z>-14)&(z<-3)
        if i==2:
            return (abs(x)<8.6)&(roles!='water')
        if i==3:
            keep = np.isin(roles,['shaft','barrel','feather','dog','tooth'])
            tri[roles=='feather'] += [1.1,1.1,-.8]
            tri[roles=='barrel'] -= [0,1.7,0]
            return keep
        return np.ones(len(tri),bool)
    compare('zuraw',tri,rgb,views,filters)


if __name__=='__main__':
    main()
