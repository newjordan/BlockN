"""python -m scripts.andong_hahoe_plates [--reload]"""
import sys
import numpy as np
from core.architecture.andong_hahoe import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(outreach='159578',crossarm='ce3923',plug='ffbc2a',shoe='f3ac45',post='aa3023',
                  beam='084754',rafter='c84b29',face='e8a45b',nose='cf7a30',red='ed3c26',ink='331919',bench='995227')
    name = 'andong_hahoe'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[-.28,.6,-1],[0,10,7],100,None),
             ('interior',[.55,.45,-1],[0,9,24],26,None),
             ('section',[-1,0,0],[0,11,16],60,None),
             ('joinery',[.8,.65,-1],[0,8.2,19],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = (abs(x)<.89)&(z>17)&(z<21)&(y<7.61)&np.isin(r,['outreach','crossarm','plug'])
            tri[r=='crossarm',:,1] += .85
            tri[r=='plug',:,1] += 1.9
            return keep
        if i==1:
            return (z>13)&(abs(x)<10)&~np.isin(r,['kawara','ridge','cap'])
        if i==2:
            return (x>=0)&(x<2)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
