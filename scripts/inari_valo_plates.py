"""python -m scripts.inari_valo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.inari_valo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='eeaa54',blade='ae4922',drift='ffcf32',snow='fbf5e6',ice='91bed4',
                  red='ce3923',blue='194377',gold='ffbf29',seat='eca458',lining='cc8949',
                  post='ce8642',ring='993718',ember='ff5f15')
    name = 'inari_valo'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'ember':[1,.14,.01]})
    tri,rgb,r = reload(path)
    views = [('exterior',[.36,.84,-1],[0,10,0],109,None),
             ('interior',[-.51,.28,-1],[19,10,9],49,(2,-2)),
             ('section',[0,0,-1],[0,13,0],101,(2,0)),
             ('joinery',[-.95,.72,-.64],[28,26,0],8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['fork','blade','drift'])&(abs(z)<1.5)&(x>8)
            tri[r=='blade',:,2] += 2.6
            tri[r=='drift',:,2] -= 2.6
            return keep
        if i==1:
            return (x>-6)&(z<30)
        if i==2:
            return (z<4)&(r!='ice')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
