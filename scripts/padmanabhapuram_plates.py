"""python -m scripts.padmanabhapuram_plates [--reload]"""
import sys
import numpy as np
from core.architecture.padmanabhapuram import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(arm='26746c',back='b96631',inner='ffbd21',outer='ffdb60',
                  kawara='bb5033',spire='f4b837',ridge='873921',fascia='542c23',
                  plinth='9a7360',court='e6c397',column='51271c',slat='d28a41',
                  screen='bb6930',capital='c07d43',shutter='854126',rail='ffb350')
    path = OUT/'padmanabhapuram.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.68,1],[0,6,0],104,None),
             ('interior',[.55,.64,1],[0,6,-25],24,None),
             ('section',[1,0,0],[0,11,-25],30,(0,.3)),
             ('joinery',[.71,.49,1],[1.43,5.62,-16.2],2.95,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<-19)&(y<8.84)&(y>4.7)&(abs(x)<13)&~np.isin(roles,['kawara','fascia','rafter','shutter'])
        if i==2:
            return (z<-12.8)&(roles!="shutter")&(tri[:,:,2].max(1)<-12.8)
        if i==3:
            keep = np.isin(roles,['arm','back','inner','outer'])&(abs(x-1.43)<.4)&(abs(z+16.2)<1.6)&(y<7)
            tri[roles=='inner'] -= [.79,0,0]
            tri[roles=='outer'] += [1.19,0,0]
            tri[roles=='back'] += [.68,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('padmanabhapuram',tri,rgb,views,filters)


if __name__=='__main__':
    main()
