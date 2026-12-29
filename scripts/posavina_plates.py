"""python -m scripts.posavina_plates [--reload]"""
import sys
import numpy as np
from core.architecture.posavina import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hook='bd662d',socket='864421',paint='ed4221',post='993819',rail='ce4222',
                  pale='e3af65',brace='c77332',pillar='bf6736',kawara='456170',spire='f7ac2a')
    path = OUT/'posavina.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.44,-1],[0,18,0],82,None),
             ('interior',[.6,.68,-1],[-17,6,-16],25,(2,-20)),
             ('section',[0,0,-1],[-17,20,-17],44,(2,-17)),
             ('joinery',[-.58,.68,-1],[-23,4.6,-23],2.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x<-8.71)&(z<-8.71)&(y<8.4)&(roles!='kawara')
        if i==2:
            return (x<-8.71)&(z<-8.71) | ((roles=='kawara')&(x<-8)&(z<-8))
        if i==3:
            keep = (x<-17.99)&(z<-17.99)&(y<4.41)&(tri[:,:,1].min(1)<4.39)&np.isin(roles,['hook','socket'])
            tri[keep&(roles=='socket')] += [0,.8,0]
            rgb[keep&(roles=='socket')] *= [.4,1.9,3.4]
            return keep
        return np.ones(len(tri),bool)
    compare('posavina',tri,rgb,views,filters)


if __name__=='__main__':
    main()
