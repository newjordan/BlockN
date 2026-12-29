"""python -m scripts.svan_krili_plates [--reload]"""
import sys
import numpy as np
from core.architecture.svan_krili import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hook='bd692d', tie='dc9145', frost='acc4d5',snow='e6f4ff',
                  iron='383034',flame='ff5913',gold='ffca29',post='ac4822',rail='da8435',
                  spoke='f8ab53',seat='8a4424',deck='c89667',knee='e19543')
    COLORS['return'] = 'cf823c'
    name = 'svan_krili'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'flame':[1,.21,.01]})
    tri,rgb,r = reload(path)
    views = [('exterior',[.36,.55,-1],[0,14,3],125,None),
             ('interior',[.36,.3,-1],[0,8,25],19,None),
             ('section',[0,0,-1],[0,25,24],57,(2,23.8)),
             ('joinery',[.75,.85,-1],[6,1.1,18],3.4,(2,16.9))]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='return',:,1] += 1.24
            return np.isin(r,['hook','return'])&(y<.8)&(x>-8)&(x<9)&(z>16)&(z<32)
        if i==1:
            return (z>19)&(abs(x)<9)&(y<15)
        if i==2:
            return (abs(z-24)<10)&(abs(x)<10)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
