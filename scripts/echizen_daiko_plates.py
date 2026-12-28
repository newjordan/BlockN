"""python -m scripts.echizen_daiko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echizen_daiko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='c7ad8a',red='bc341a',hashira='b24222',barrel='b83911',hide='ffebc6',
                  stud='352221',band='f3aa28',sling='e8ad48',mallet='431e14',cotter='ffc32d',
                  lever='b03013',arbor='de9959',journal='333442',bearing='d39b53',masu='ecac33')
    path = OUT/'echizen_daiko.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.36,-1],[0,15,0],106,None),
             ('interior',[.45,.38,-1],[0,4,0],25,None),
             ('section',[1,0,0],[0,21,0],49,(0,.2)),
             ('joinery',[.61,.46,-1],[0,6.3,-1.65],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<13)&(y<9)&(z>-5)&(z<9)
        if i==2:
            return (tri[:,:,0].min(1)<3.5)&(tri[:,:,0].max(1)>-3.5)&(abs(z)<11)
        if i==3:
            keep = (abs(x)<3)&np.isin(roles,['arbor','cotter','lever','journal','bearing'])
            tri[roles=='cotter'] -= [0,0,1.35]
            tri[roles=='lever'] -= [0,0,-1.2]
            return keep
        return np.ones(len(tri),bool)
    compare('echizen_daiko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
