"""python -m scripts.gondar_meskel_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gondar_meskel import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='b74c25',head='e59347',pin='22ac95',key='ffcc42',gold='ffce42',
                  red='ed421f',blue='25518a',hay='e2a456',reed='d49241',ochre='bb7233',deck='a65d30')
    name = "gondar_meskel"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.35,.38,-1],[0,12,0],78,None),
             ('interior',[.18,.16,-1],[5,4,-20],18,(2,-24)),
             ('section',[0,0,-1],[0,14,0],76,(2,0)),
             ('joinery',[1,.42,.48],[0,8.3,23],7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='head'] += [0,1.4,0]
            tri[r=='pin'] += [1.45,0,0]
            tri[r=='key'] -= [0,1.4,0]
            return (z>14)&(abs(x)<.6)&np.isin(r,['heel','head','pin','key'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
