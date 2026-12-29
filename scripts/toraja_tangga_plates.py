"""python -m scripts.toraja_tangga_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toraja_tangga import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='57694b',fork='b75529',spine='e39a50',butterfly='ffcf42',
                  reed='806141',straw='a6834d',smoke='564438',crest='2c2426',
                  gold='f6af2e',ink='201723',red='bd321e',ivory='ffeac3',
                  mast='94401f',pillar='502728',rib='e78c3c',link='e39a50')
    name = 'toraja_tangga'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.65,-1],[0,23,19],157,None),
             ('interior',[.46,.28,-1],[0,33,80],32,(2,73)),
             ('section',[1,0,0],[0,34,78],61,(0,0)),
             ('joinery',[.57,1,-1],[0,39.65,78],4.1,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='butterfly',:,1] += .69
            return np.isin(r,['fork','spine','butterfly'])&(abs(z-78)<1)
        if i==1:
            return (z>70)&(abs(x)<14)&(z<97)
        if i==2:
            return (z>46)&(abs(x)<15)&~np.isin(r,["reed","straw","smoke","red","crest"])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
