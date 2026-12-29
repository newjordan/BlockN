"""python -m scripts.kiryu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiryu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(race='ab5524',fork='16b799',peg='ffb122',shuttle='df3923',stop='653325',
                  glass='88d4de',gold='ffc131',brocade='b41b39',silk='fff7db',pillar='c1321f',
                  roller='ad3123',heddle='e7ae66',hashira='b2381a',chord='e48a43')
    path = OUT/'kiryu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.22,.77,-1],[0,10,21],181,None),
             ('interior',[.48,.46,-1],[0,2.1,4],21,None),
             ('section',[1,0,0],[0,16,13],55,None),
             ('joinery',[.48,.52,-1],[0,2.15,2],3.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9)&(z>0)&(z<9)&(y<5)&~np.isin(roles,["ishi","brace","hashira"])
        if i==2:
            return (x<.5)&(x>-10)
        if i==3:
            keep = (abs(x)<3)&(abs(z-2)<.4)&np.isin(roles,['race','fork','shuttle','peg','stop'])
            tri[keep&(roles=='shuttle'),:,1] += .94
            tri[keep&(roles=='fork'),:,1] += .47
            tri[keep&(roles=='peg'),:,1] += .47
            tri[keep&(roles=='peg'),:,2] -= .8
            rgb[keep] *= 1.23
            return keep
        return np.ones(len(x),bool)
    compare('kiryu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
