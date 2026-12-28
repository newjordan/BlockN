"""python -m scripts.unchu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.unchu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pond='407887',cheek='aa3523',panel='942c20',cloudArm='ed9849',standard='993925',
                  cotter='ffd131',sling='db8425',cloud='e1f3f2',halo='ffb929',hair='282131',gold='ffc245',
                  silk='148b89',sleeve='be2322',taiko='ae1921',hide='fff3cb',flute='ffc231',
                  bronze='dd9e36',robe='36796a',lotus='bb4645',walk='da9355',yoke='b85f2c')
    path = OUT/'unchu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.62,-1],[0,6,-12],94,None),
             ('interior',[.31,.18,-1],[10,8.4,13],11,None),
             ('section',[0,0,-1],[0,15,0],63,(2,0)),
             ('joinery',[1,.62,-.67],[8.75,10.28,14.55],2.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>11)&(y<12)
        if i==3:
            keep = (abs(x-8.75)<1.2)&(z>12)&np.isin(roles,['standard','cloudArm','cotter','yoke'])
            tri[roles=='cotter',:,1] += .77
            tri[roles=='cloudArm',:,2] -= 1.15
            return keep
        return np.ones(len(tri),bool)
    compare('unchu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
