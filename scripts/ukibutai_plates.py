"""python -m scripts.ukibutai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ukibutai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='428da5',gilt='ffbf36',deck='d58b50',walk='edb973',ear='b73520',
                  cheek='d68543',band='425261',guide='9d4726',stop='efaa28',jaw='ad6434',
                  pontoon='713828',hashira='c03418',pine='438053',paper='fff2dc',rail='bc2812')
    path = OUT/'ukibutai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.73,-1],[0,3,-3],88,None),
             ('interior',[.46,.45,1],[0,2,-30],13,None),
             ('section',[-1,0,0],[0,7,-2],78,(0,-6)),
             ('joinery',[.75,.6,-1],[11,0,-36],4.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<5.8)&(z<-22)&(abs(x)<10)&~np.isin(roles,["taruki","kawara","fascia"])
        if i==2:
            return roles!='water'
        if i==3:
            keep = (x>9.9)&(z<-34)&np.isin(roles,['guide','stop','jaw','head','gilt','ear','cheek','band','cleat'])
            tri[roles=='stop',:,0] += .95
            tri[np.isin(roles,['ear','band','cleat'])&(z<-36),:,2] -= .65
            return keep
        return np.ones(len(tri),bool)
    compare('ukibutai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
