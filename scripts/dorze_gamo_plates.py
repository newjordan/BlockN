"""python -m scripts.dorze_gamo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dorze_gamo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lower='c47621',upper='efa743',key='ae3217',rib='803519',pad='624637',
                  red='a3301a',cream='ffedb3',brown='995022',straw='ebb157',honey='d48e35',
                  mat='a96a38',bench='f6c267',hearth='583629',jamb='d08d41')
    name = 'dorze_gamo'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.26,.48,-1],[0,15,-5],81,None),
             ('interior',[.38,.54,-1],[0,11,4],39,(2,-.1)),
             ('section',[0,0,-1],[0,20,0],45,(2,0)),
             ('joinery',[1,.55,-.45],[9,28.5,.6],7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (y>26)&(abs(np.arctan2(z,x)-np.pi/48)<=np.pi/12+1e-6)&np.isin(r,['lower','upper','key'])
            angle = np.arctan2(z,x)-np.pi/48
            keep &= ((r!="upper") | (angle>-.11)) & ((r!="lower") | (angle<.11))
            tri[keep&(r=='key'),:,1] += 2.25
            tri[keep&(r=='upper'),:,1] += .72
            return keep
        if i:
            return abs(x)<17
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
