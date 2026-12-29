"""python -m scripts.matsue_tsuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_tsuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cradle='cb6637',shoe='edac55',key='a32223',water='477780',lamp='ffac39',gold='ffc453',paper='ffe2a5',rail='df4227',bow='ae3626',ballast='5e5150',pale='bd3218',bed='552722',lath='b73722')
    path = OUT/'matsue_tsuki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.86,-1],[0,4,0],110,None),
             ('interior',[.45,.45,-1],[-27.5,8,0],26,(2,0)),
             ('section',[0,0,-1],[0,10,0],76,(2,0)),
             ('joinery',[.48,.41,-1],[-15.5,0,-42.8],8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(z)<9)&(x<-19)&(y<15.6)&~np.isin(roles,['kawara','paper','renji','lath','fascia','taruki','ballast','cradle'])
        if i==2:
            return (abs(z)<9)&(roles!='water')
        if i==3:
            keep = (x<0)&(abs(z+42.8)<.8)&np.isin(roles,['shoe','key','cradle','bed'])
            tri[keep&(roles=='cradle'),:,1] += 1.42
            tri[keep&(roles=='key'),:,2] -= 1.7
            return keep
        return np.ones(len(x),bool)
    compare('matsue_tsuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
