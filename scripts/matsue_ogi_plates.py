"""python -m scripts.matsue_ogi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_ogi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(leaf='bf4626',ochre='ffb452',axle='317477',key='e93713',post='ae3219',
                  gold='ffbd3a',paper='ffedcd',lamp='fa5122',skin='ffe5b0',stave='b93719')
    path = OUT/'matsue_ogi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.82,.64,-1],[0,20,0],71,None),
             ('interior',[.5,.52,-1],[3,6,2],19,(2,-2)),
             ('section',[0,0,-1],[0,26,0],65,(2,0)),
             ('joinery',[-1,.68,-.6],[17,7,0],7.2,None)]
    x,y,z = tri.mean(1).T
    tall = np.isin(roles,["post","shinbashira"])
    original = tri[tall].copy()
    def filters(i):
        if i==1:
            tri[tall,:,1] = np.minimum(tri[tall,:,1],8.65)
            return ((y<8.68)|tall)&(x<12)&(x>-12)&(z<12)&~np.isin(roles,["kawara","cap","rafter"])
        if i==2:
            tri[tall] = original
            return z<2
        if i==3:
            keep = (x>15)&np.isin(roles,['key','axle','seat','leaf','ochre'])
            blades = keep&np.isin(roles,['leaf','ochre'])
            tri[blades, :, 1] += np.floor((y[blades]-5+.0001)/.22)[:,None]*.2
            tri[keep&(roles=='key')] += [-1.6,1,1.2]
            tri[keep&(roles=="axle")] += [-1.6,.5,1.2]
            return keep
        return np.ones(len(tri),bool)
    compare('matsue_ogi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
