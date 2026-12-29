"""python -m scripts.sibiu_breasla_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sibiu_breasla import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(dragon='d07734',trimmer='984622',pin='ffd84d',hill='798053',slate='255467',
                  red='ad3020',rim='f59546',copper='ae4326',louvre='ce995e',finial='ffc834')
    name = 'sibiu_breasla'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.36,.38,-1],[0,16,0],132,None),
             ('interior',[-1,.55,-.37],[0,10,-3],13,None),
             ('section',[-1,0,0],[0,22,7],53,(0,0)),
             ('joinery',[.34,.94,-1],[7.1,4.5,18.1],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (x>4)&(x<11)&(y<5)&(z>15)&np.isin(r,['dragon','trimmer','pin'])
            tri[keep&(r=='dragon'),:,1] += .74
            tri[keep&(r=='pin'),:,1] += 1.62
            return keep
        if i==1:
            return (z<2.8)&(abs(x)<5)&(y<15)&~((x<0)&np.isin(r,["shaft","louvre"]))
        return abs(x)<14 if i==2 else np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
