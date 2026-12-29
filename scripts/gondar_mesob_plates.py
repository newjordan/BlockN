"""python -m scripts.gondar_mesob_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gondar_mesob import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(drum='974728',eucalyptus='c37740',key='ffbd22',ivory='fff0c9',coffee='321821',
                  straw='df9948',honey='cd8038',flax='edb866',madder='b33419',jade='167467',
                  floor='deae77',gold='ffbd22',screen='e6a768',bench='884528',rib='b56d38')
    name = 'gondar_mesob'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.3,.46,-1],[0,14,0],88,None),
             ('interior',[.32,.65,-1],[10,4,-16],26,(2,-25)),
             ('section',[0,0,-1],[0,18,0],89,(2,0)),
             ('joinery',[.55,.46,-1],[0,32.85,-9],5.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='drum',:,1] += 1.25
            for side in (-1,1):
                mask = (r=="key")&(side*(y-32.55)>0)
                tri[mask] += [-side*.36,0,-2]
            return np.isin(r,['eucalyptus','drum','key'])&(abs(x)<.825)&(abs(z+9)<1)
        if i==1:
            return (tri[:,:,1].min(1)<7)&~np.isin(r,['straw','honey','flax','rib'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
