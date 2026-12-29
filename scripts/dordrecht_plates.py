"""python -m scripts.dordrecht_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dordrecht import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='468898',glass='64b7c5',pantile='b94527',panel='284e48',gable='285452',
                  trim='fff2cf',arm='fff3cc',rod='252831',rail='f5e7c3',stile='e2cf99',deck='d9924c',
                  cap='dea257',bed='ad5827',tusk='27bfaa',journal='ffc345',ballast='952c19',desk='ecbb70')
    path = OUT/'dordrecht.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.98,-1],[0,8,0],136,None),
             ('interior',[.52,.46,-1],[34,13,0],36,(2,-4)),
             ('section',[0,0,-1],[-4,14,0],38,(2,-6)),
             ('joinery',[.72,.52,-1],[-11,4.5,-4],4.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-34)<14)&(abs(z)<9)&(y>=4.3)&(tri[:,:,1].max(1)<19.1)&(roles!='pantile')
        if i==2:
            return (tri[:,:,0].min(1)<20)&(tri[:,:,0].max(1)>-20)&(abs(z)<7)&(roles!='water')
        if i==3:
            keep = (abs(z+4)<1)&(y<6)&np.isin(roles,['cap','bed','journal','tusk'])
            tri[keep&(roles=='cap')] += [0,1.32,0]
            tri[keep&(roles=='tusk')] += [0,0,-1.17]
            tri[keep&(roles=='journal')] += [0,.42,.48]
            return keep
        return np.ones(len(tri),bool)
    compare('dordrecht',tri,rgb,views,filters)


if __name__=='__main__':
    main()
