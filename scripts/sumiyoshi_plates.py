"""python -m scripts.sumiyoshi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import sumiyoshi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffcc54',chigi='f3d388',billet='dfad68',rail='ea361f',
                  arch='bc3618',baluster='ca3218',hashira='dc3918',gable='fff4db',
                  court='cdc5ad',water='397d90',tie='cf3918',sill='cc3218',panel='ffefd0',
                  bark='56382e',cypress='674335',ridge='9e3722',jamb='ed431e',barge='ca3918')
    path = OUT/'sumiyoshi.glb'
    if '--reload' not in sys.argv:
        export(path,sumiyoshi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.85,-.68],[5,5,8],110,None),
             ('interior',[-.49,.62,-1],[0,5,1],21,(2,-5)),
             ('section',[-1,0,0],[0,1,-30],31,(0,-.3)),
             ('joinery',[.62,.32,-1],[0,14,-10.8],6.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(z)<11)&(abs(x)<8)&(y<8.5)&~np.isin(roles,['plaster','gable','taruki','bark','cypress'])
        if i==2:
            return (z<-14)&(z>-46)&(x<3)&(roles!='water')
        if i==3:
            return (z<1)&(x<10)
        return np.ones(len(tri),bool)
    compare('sumiyoshi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
