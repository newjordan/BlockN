"""python -m scripts.pinisi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.pinisi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lagoon='40858a',deck='bb7643',mast='c87639',fork='ab3122',peg='15ceb8',
                  ochre='ffba38',linen='ffeed0',madder='bb3020',post='ad4424',gable='922e17',
                  kawara='754330',rafter='e59143',knee='ffc263',tie='da7731')
    file = OUT/'pinisi.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.38,.52,-1],[0,17,20],268,None),
             ('interior',[.24,.18,-1],[0,16,42],38,None),
             ('section',[0,0,-1],[0,14,42],38,None),
             ('joinery',[.57,.48,-1],[0,20.4,-20],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>39)&(abs(x)<11)&(y>=3.8)
        if i==2:
            return ((z>41)&(z<45)&(abs(x)<11))|((roles=="sill")&(abs(x)<11))
        if i==3:
            keep = (abs(x)<8)&(z<0)&((y>16)|(roles=="mast"))&np.isin(roles,['mast','fork','peg'])
            for s in (-1,1):
                tri[keep&(roles=='fork')&((z+20)*s>0)] += [0,0,s*.8]
            tri[keep&(roles=='peg')] += [0,.72,-1.2]
            return keep
        return np.ones(len(tri),bool)
    compare('pinisi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
