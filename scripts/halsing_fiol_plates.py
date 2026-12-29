"""python -m scripts.halsing_fiol_plates [--reload]"""
import sys
import numpy as np
from core.architecture.halsing_fiol import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine='eba855',queen='eb9039',tie='ac4929',tusk='16c9b3',red='b83120',
                  blue='286586',string='ffcb51',light='ffdf72',ebony='2a1820',
                  rim='b14a24',slate='323d55',ash='465468',rafter='be692b')
    name = 'halsing_fiol'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'light':[1,.54,.12]})
    tri,rgb,r = reload(path)
    views = [('exterior',[-.68,.4,-1],[0,10,0],80,None),
             ('interior',[.32,.19,-1],[0,8,0],20,None),
             ('section',[0,0,-1],[0,12,0],48,(2,-1)),
             ('joinery',[.65,.7,-1],[6,15,0],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            tri[r=='queen',:,1] += 2.4
            tri[r=='tusk',:,2] -= 1.35
            return (abs(z)<1)&np.isin(r,['queen','tie','tusk'])
        if i==1:
            return (z>-1)&(z<20)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
