"""python -m scripts.roto_waka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roto_waka import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='ae3623',north='e3994e',south='964921',pin='1bb69a',pou='91281e',
                  post='91281e',jade='168880',shell='ffedbc',red='cb3325',wall='58251d',
                  thatch='ba8546',reed='ce995b',lake='327988',barge='922619',hull='ae602e')
    name = 'roto_waka'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.45,.68,-1],[0,6,5],113,None),
             ('interior',[.55,.28,-1],[0,10,12],36,None),
             ('section',[0,0,-1],[0,11,16],42,None),
             ('joinery',[1,.7,-.65],[0,19.6,0],8.8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = (abs(z)<4.1)&np.isin(r,['fork','north','south','pin'])
            keep &= ~(((r=='north')&(z>1))|((r=='south')&(z< -1)))
            tri[r=='north'] += [.65,1.8,0]
            tri[r=='south'] += [-.65,1.8,0]
            tri[r=='pin',:,0] += 1.95
            return keep
        if i==1:
            return (z>5)&~np.isin(r,['reed','thatch'])
        if i==2:
            return ((z>14)&(z<18))|np.isin(r,['plate','ishi','ridge'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
