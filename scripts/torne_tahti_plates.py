"""python -m scripts.torne_tahti_plates [--reload]"""
import sys
import numpy as np
from core.architecture.torne_tahti import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='b74c25',head='e59347',pin='22ac95',key='ffcc42',gold='ffce42',
                  red='ba3723',rust='933124',glass='ffc75c',pine='438687',tar='265062',deck='ce8e56')
    name = "torne_tahti"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.35,.44,-1],[0,25,0],74,None),
             ('interior',[.24,.25,-1],[0,10,7],33,(2,-3)),
             ('section',[0,0,-1],[0,26,0],68,(2,0)),
             ('joinery',[-.38,1,.27],[0,25,10],3.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='head'] += [0,0,-.7]
            tri[r=='key'] -= [0,0,-.7]
            return (z>4)&(abs(x)<.6)&np.isin(r,['heel','head','pin','key'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
