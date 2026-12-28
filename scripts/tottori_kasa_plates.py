"""python -m scripts.tottori_kasa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tottori_kasa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gilt='ffc64a',bell='eeb73b',red='cf2933',jade='078878',ivory='fff1c8',
                  indigo='243a74',rib='bd581b',fork='bc4722',axle='ffbb31',stay='3ca9ac',
                  mast='893819',tier='e49a55',seat='862b33',boss='f2972b')
    file = OUT/'tottori_kasa.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.25,.95,1],[0,11,0],188,None),
             ('interior',[.46,.39,1],[0,17,0],52,None),
             ('section',[0,0,1],[0,17,0],46,None),
             ('joinery',[.56,.62,1],[1.85,30.55,0],2.88,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            inside = (abs(x)<17.5)&(.5*abs(x)+np.sqrt(.75)*abs(z)<17.5)
            skin = np.isin(roles,['ivory','red','jade','indigo','gilt'])
            return inside&((z<0)|~skin)
        if i==2:
            return (abs(z)<1.6)&(abs(x)<17.5)
        if i==3:
            # Select a single radial stave and pull the peg and stay apart.
            keep = (x>.7)&(x<12)&(abs(tri[:,:,2])<.201*tri[:,:,0]).all(1)&np.isin(roles,['fork','axle','stay'])
            tri[keep&(roles=='stay')] += [0,.83,0]
            tri[keep&(roles=='axle')] += [0,0,1]
            return keep
        return np.ones(len(tri),bool)
    compare('tottori_kasa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
