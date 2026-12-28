"""python -m scripts.althing_winter_plates [--reload]"""
import sys
import numpy as np
from core.architecture.althing_winter import members, height
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(west='df7134',east='369891',dog='ffbd39',grass='8fa958',peat='778c45',
                  moss='adc15e',strand='829aab',arch='d0884a',gable='81412f',slat='c67d45',
                  sun='ffbe42',horn='ffb549',wool='ac3732',gold='efa82e',lamp='ffe286',tier='966347')
    path = OUT/'althing_winter.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.37,.53,1],[0,4,3],228,None),
             ('interior',[.44,.32,1],[0,14,0],42,None),
             ('section',[0,0,1],[0,15,0],38,None),
             ('joinery',[.55,.44,1],[0,height(1,4.8)+.6,0],3.9,None)]
    x,y,z = tri.mean(1).T

    def filters(i):
        long = np.isin(roles,["sill","deck","tier"])
        if i in (1,2):
            depth = 14 if i==1 else 1.9
            tri[long,:,2] = np.clip(tri[long,:,2],-depth,depth)
        if i==1:
            return (abs(x)<13)&((abs(z)<14)|long)&~np.isin(roles,['grass','peat','moss','deck','strand','plinth'])
        if i==2:
            return (abs(x)<13)&((abs(z)<1.9)|long)&(roles!='strand')
        if i==3:
            keep = (abs(x)<1.1)&(abs(z)<1)&np.isin(roles,['west','east','dog'])
            for r,d in [('west',-.38),('east',.38)]:
                tri[keep&(roles==r),:,0] += d
            tri[keep&(roles=='dog'),:,2] += 1.12
            return keep
        return np.ones(len(tri),bool)
    compare('althing_winter',tri,rgb,views,filters)


if __name__=='__main__':
    main()
