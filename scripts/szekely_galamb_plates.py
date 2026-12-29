"""python -m scripts.szekely_galamb_plates [--reload]"""
import sys
import numpy as np
from core.architecture.szekely_galamb import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(madder='a62624',ochre='ffbe43',green='658052',pine='be6031',
                  fork='944123',lintel='d78f45',drift='ffd84a',divider='db9e50',shelf='d88a52',deck='ad672b',seat='db8541',kawara='365261')
    name = 'szekely_galamb'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.58,.59,1],[0,15,1],95,None),
             ('interior',[.58,.5,1],[9,12.6,41],11,None),
             ('section',[0,0,-1],[0,9,40],35,(2,42)),
             ('joinery',[.58,.64,1],[6,10.4,42],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (z>41)&np.isin(r,['fork','drift','lintel'])
            tri[keep&(r=='lintel'),:,1] += 1.85
            tri[keep&(r=='drift'),:,2] += 1.65
            return keep
        if i==1:
            return (z>39)&np.isin(r,['divider','shelf','board','deck','lintel','fork','drift','sill'])&(y<14.66)
        if i==2:
            return z>35
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
