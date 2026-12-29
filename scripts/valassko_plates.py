"""python -m scripts.valassko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.valassko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(queen='f09a44',tie='aa4824',heel='19dabe',hare='ffc935',
                  slate='282239',ash='514354',smoke='413445',principal='ce6534',
                  log='985335',board='713820',sill='c54124',gilt='ffc132',glass='49adbb',
                  honey='ffcf66',mast='6b2a1b',floor='dc9756',pew='97411e',strainer='d17332')
    name = 'valassko'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.46,-.69],[0,17,-6],72,None),
             ('interior',[.45,.22,-1],[0,10,12],33,None),
             ('section',[0,0,-1],[0,11,0],27,(2,-.05)),
             ('joinery',[.73,.53,-1],[4,10.6,0],4.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (z>4)&~np.isin(r,['ash','slate','smoke','purlin'])&((x<9)|(z>19)|(y>10))
        if i==2:
            return ((z>-2)&(z<4) | (r=='floor'))&(r!='base')
        if i==3:
            keep = (abs(z)<1)&np.isin(r,['tie','queen','heel','hare'])
            tri[r=='queen',:,1] += 1.6
            tri[r=='heel',:,2] -= 1.1
            tri[r=='hare'] += [-1,.02,-1.15]
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
