"""python -m scripts.paro_rabsel_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paro_rabsel import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='b33020',jade='14898a',gold='ffc043',grass='647b46',path='bc9c78',
                  root='993724',reach='ed962d',beak='178980',mat='f2c468',
                  slate='533a38',rust='a5432d',tile='783528')
    name = 'paro_rabsel'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.35,.45,-1],[0,27,0],159,None),
             ('interior',[.28,.68,-1],[0,12,20],49,(2,1)),
             ('section',[0,0,-1],[0,40,18],86,(2,17)),
             ('joinery',[.84,.7,-1],[0,8.5,-3],7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='root',:,1] -= 1.35
            tri[r=='beak',:,1] += 1.35
            return (abs(x)<1)&(y<10)&(z<1)&np.isin(r,['root','reach','beak'])
        if i==1:
            return (abs(x)<22)&(y<15.9)&(y>9.4)
        if i==2:
            return (abs(x)<28)&(z<46)
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
