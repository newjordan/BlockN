"""python -m scripts.skidegate_ember_plates [--reload]"""
import sys
import numpy as np
from core.architecture.skidegate_ember import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shore='837f72',cedar='a3552f',honey='dc9351',char='192229',oxide='ca3720',
                  shell='fff4c8',bark='806253',ash='947564',split='ac8972',batten='56372b',
                  fork='b76634',spine='efb566',pin='ea3921',spar='a65e30',base='78482e')
    name = 'skidegate_ember'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.52,.44,-1],[0,10,-5],79,None),
             ('interior',[.19,.24,-1],[0,7,2],26,(2,-5)),
             ('section',[0,0,-1],[0,9,0],46,(2,-5)),
             ('joinery',[1,.83,-.65],[4.4,15.1,0],7.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (x>1)&(abs(z)<3.01)&np.isin(r,['fork','spine','pin'])
            tri[keep&(r=='spine'),:,1] += 1.9
            tri[keep&(r=='pin'),:,0] += 2.2
            return keep
        if i==2:
            return (z<3)|(r=="base")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
