"""python -m scripts.trongsa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.trongsa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbd39',vermilion='a32918',jade='39a595',shake='465c68',
                  rock='535967',wing='a19982',pillar='a83721',span='c48142')
    for n in range(6):
        COLORS[f'arm{n}'] = 'ad5124' if n%2 else 'dc9656'
        COLORS[f'lock{n}'] = 'ffca31'
    path = OUT/'trongsa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.56,-.64],[0,10,0],125,None),
             ('interior',[.4,.48,-1],[0,9,9],20,(2,2)),
             ('section',[-1,0,0],[0,12,0],84,(0,0)),
             ('joinery',[-1,.52,.72],[-6,2.8,-20],7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9)&(z>1)&(z<24)&(y<11)&np.isin(roles,['board','pillar','jade','gold','vermilion','summer','landing'])
        if i==2:
            return (x<10)&(x>-10)
        if i==3:
            keep = (z<0)&(abs(x)<10)&np.isin(roles,['arm1','arm2','arm3','lock2'])
            for role,h in [('arm2',1),('arm3',2),('lock2',.5)]:
                tri[keep&(roles==role),:,1] += h
            tri[keep&(roles=='lock2'),:,0] -= 2
            return keep
        return np.ones(len(tri),bool)
    compare('trongsa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
