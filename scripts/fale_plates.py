"""python -m scripts.fale_plates [--reload]"""
import sys
import numpy as np
from core.architecture.fale import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='943823',sennit='ffc139',saddle='d48640',bundle='edac5e',
                  mast='963621',binding='ffb72e',palm='c28442',leaf='e8b468',crest='793719',
                  mat='cc823f',rush='f4c981',coral='998575',rib='9c3c25')
    path = OUT/'fale.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.31,-1],[0,8,0],70,None),
             ('interior',[.5,.4,-1],[7,9,3],38,None),
             ('section',[1,0,0],[0,9,0],44,None),
             ('joinery',[1,.55,-.7],[30,5.26,0],3.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>-.7)&(x<21)
        if i==2:
            return (abs(x)<3)|np.isin(roles,["crest","ridge"])|((abs(z)<.41)&(abs(x)<13)&(y<.1))
        if i==3:
            keep = (x>29)&(abs(z)<1)&np.isin(roles,['fork','sennit','saddle'])
            tri[keep&(roles=='saddle')] += [0,.42,0]
            tri[keep&(roles=='sennit')] += [1,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('fale',tri,rgb,views,filters)


if __name__=='__main__':
    main()
