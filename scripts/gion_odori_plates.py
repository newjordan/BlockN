"""python -m scripts.gion_odori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gion_odori import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hashira='a03c19',wall='fff0d2',gilt='ffb927',lamp='ff4825',seat='c9512b',
                  curtain='873359',sakura='ff977b',roller='dc8733',cap='b82c19',shoe='96592c',axle='ffc045')
    path = OUT/'gion_odori.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.69,.43,-1],[0,21,0],61,None),
             ('interior',[.4,.62,-1],[0,7,0],53,None),
             ('section',[0,0,-1],[0,20,0],57,None),
             ('joinery',[.6,.52,-1],[9,.2,0],3.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (y<18)&((z>-3)|(x*x+z*z<133))&~np.isin(roles,['ishi','ridge','taruki','kawara'])
        if i==2:
            return ((abs(z)<1.6)|(y>38))&~np.isin(roles,['ishi'])
        if i==3:
            keep = (x>8)&(abs(z)<.56)&np.isin(roles,['cap','shoe','foot','sole','roller','axle'])
            tri[keep&(roles=='cap')] += [0,.74,0]
            tri[keep&(roles=='axle')] += [.68,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('gion_odori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
