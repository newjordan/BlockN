"""python -m scripts.misogi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.misogi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='329ead',bank='73865b',beam='d59151',brace='b86338',
                  lining='dd944f',walk='edbc7f',rail='ffc568',deck='ad4124',
                  hashira='c43820',bearing='42867a',axle='b85b26',fork='da8341',
                  head='ffcc36',tusk='ffcc36',end='da8341',sole='df954b',side='b93721',
                  pour='f5b752',rim='c5ad87',basin='977e67',shoe='d58d36')
    path = OUT/'misogi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.59,-.58],[0,8,59],130,None),
             ('interior',[-.36,.4,-1],[13,6,94],23,(2,90)),
             ('section',[-1,0,0],[0,8,89],22,(0,0)),
             ('joinery',[1,.54,.76],[1.7,8,89.1],2.6,(0,.58))]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return x>2
        if i==2:
            return x<3
        if i==3:
            mask = (abs(z-89.1)<1)&((x>0)|(roles=='axle'))&np.isin(roles,'axle bearing fork tusk head end shoe strap'.split())
            tri[np.isin(roles,['tusk','head']),:,1] += .78
            tri[(roles=='bearing')&(y>8),:,1] += .47
            return mask
        return np.ones(len(tri),bool)
    compare('misogi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
