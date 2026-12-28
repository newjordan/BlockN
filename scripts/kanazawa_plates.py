"""python -m scripts.kanazawa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pond='477081',snow='f6fafc',frost='ccdceb',needle='184639',islet='aabbc1',
                  lower='ea7825',upper='13ac9f',neck='945431',collar='e2b575',rope='ffd589',
                  paper='fff0ce',post='993c24',bracket='bc6927',base='676576')
    path = OUT/'kanazawa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.27,.54,1],[0,6,12],105,None),
             ('interior',[.54,.48,1],[0,5,0],22,None),
             ('section',[1,0,0],[0,9,6],32,None),
             ('joinery',[.58,.6,1],[0,18.4,16],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12.1)&(z<9)&(y<9.25)&~np.isin(roles,["rafter","kawara","frost"])&((z<5.8)|~np.isin(roles,['paper','renji','sill']))
        if i==2:
            return ((x<.2)&(x>-5.8)&(z<23))|(roles=='spine')&(abs(x)<11)
        if i==3:
            keep = (abs(x)<1)&(y>16)&np.isin(roles,['neck','collar','lower','upper'])
            tri[keep&(roles=='collar')] += [0,1,0]
            tri[keep&(roles=='lower')] += [-1.1,0,0]
            tri[keep&(roles=='upper')] += [0,0,1.1]
            return keep
        return np.ones(len(tri),bool)
    compare('kanazawa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
