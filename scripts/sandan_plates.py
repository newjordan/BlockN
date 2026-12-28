"""python -m scripts.sandan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sandan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(terrace='726f59',curb='887b69',runner='aa3422',pier='696462',
                  barrel='ba5425',tusk='ffce30',journal='542426',bush='427579',
                  coupler='e19747',handspike='fcd689',rail='b33d25',stile='e29647',
                  strap='38545b',haul='eabc78',summer='953621')
    path = OUT/'sandan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.85,.57,-1],[0,21,0],128,None),
             ('interior',[.32,.23,-1],[7,14,-7],17,None),
             ('section',[1,0,0],[0,27,0],109,None),
             ('joinery',[.52,.52,-1],[7,12.2,-8.6],4.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(z)<12)&(abs(x-7)<8)&(y<20.7)&((x<12)|(z>-5))
        if i==2:
            # Offset longitudinal cut follows the three gate axes.
            return x<np.where(abs(z)<19,7.15,-6.85)
        if i==3:
            keep = (abs(x-7)<1.6)&(abs(z+8)<2)&np.isin(roles,['rail','stile'])
            tri[roles=='rail'] += [0,.18,-.9]
            return keep
        return np.ones(len(tri),bool)
    compare('sandan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
