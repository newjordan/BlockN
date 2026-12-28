"""python -m scripts.nara_yumi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nara_yumi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sand="cabe99",base="908576",pillar="b73519",fork="ac481e",tongue="d79044",draw="ffbc16",bow="ad3b19",banner="272450",gold="ffbe28",ink="261817",ivory="fffceb",string="7c2212")
    path = OUT/'nara_yumi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.62,.75,-1],[0,6,10],132,None),
             ('interior',[.53,-.15,-1],[-23,7,0],23,None),
             ('section',[0,0,-1],[-23,8,0],25,None),
             ('joinery',[.49,.66,-1],[-23,10.5,0],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x<-12)&(z>=-.51)&(z<18)&~np.isin(roles,['kawara','board','base','sand'])
        if i==2:
            return (x<-12)&(abs(z)<1)
        if i==3:
            keep = (x<0)&(abs(z)<1)&np.isin(roles,['fork','tongue','draw'])
            tri[roles=='tongue'] += [1.2,0,0]
            tri[roles=='fork'] -= [.75,0,0]
            tri[roles=='draw'] -= [0,0,1.6]
            return keep
        return np.ones(len(tri),bool)
    compare('nara_yumi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
