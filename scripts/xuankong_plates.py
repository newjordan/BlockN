"""python -m scripts.xuankong_plates [--reload]"""
import sys
import numpy as np
from core.architecture.xuankong import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(rock='62564d', jaw='948678', lip='ad9b85', stop='877964',
                  column='ce3720', silk='ffdda2', rail='d44419', lock='ffc12b',
                  needle='ae4921', stupa='f4b132', finial='ffbe33', kawara='28736c',
                  dou='43b1aa', gong='ffa322', plate='cf371c', panel='ac2d19')
    path = OUT/'xuankong.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.48,.39,-1],[0,22,-6],101,None),
             ('interior',[.4,.22,-1],[0,23,-4],22,(2,-7)),
             ('section',[-1,0,0],[0,18,-5],30,(0,.99)),
             ('joinery',[-1,.6,-.5],[1,19.2,1.9],4.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,['rock','ishi'])&(abs(x)<12)&(y<26.3)&(y>19)
        if i==2:
            return (x<=2)&(x>0)
        if i==3:
            keep = (x>0)&(x<2)&np.isin(roles,['jaw','lip','needle','lock','stop'])
            tri[roles=='lock',:,0] -= 1.55
            return keep & ((x>=1)|np.isin(roles,['lock','needle','stop']))
        return np.ones(len(tri),bool)
    compare('xuankong',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
