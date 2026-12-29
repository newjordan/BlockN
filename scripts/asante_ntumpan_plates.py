"""python -m scripts.asante_ntumpan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.asante_ntumpan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='c18256',clay='aa4024',lime='fff1cd',gold='ffbe39',pad='bc5d37',
                  straw='e9ac4e',reed='bf813e',honey='d49a40',plate='da783a',peg='ffcf4a',
                  fork='873420',shell='923822',hide='ffe5aa',rail='51221a',tie='cc7038')
    name = 'asante_ntumpan'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.46,1.1,-1],[0,7,0],114,None),
             ('interior',[.47,.27,-1],[1,4,36],19,None),
             ('section',[-1,0,0],[0,11,34],27,(0,0)),
             ('joinery',[.62,.5,-1],[0,10,28],4.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (z>27)&(z<29)&np.isin(r,['fork','plate','peg'])
            tri[keep&(r=='plate'),:,1] += 1.65
            tri[keep&(r=='peg'),:,2] -= 1.6
            return keep
        if i==1:
            return (z>29)&(y<10)
        if i==2:
            return (z>25)&(abs(x)<24.9)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
