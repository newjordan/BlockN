"""python -m scripts.norberg_plates [--reload]"""
import sys
import numpy as np
from core.architecture.norberg import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='a12f22',screen='e3b06e',mast='713623',queen='ae492a',spar='bc723d',
                  lifter='e6953a',drive='ffd249',backer='bf3521',arbor='764127',ram='c58e58',
                  tappet='eeab42',shoe='343745',die='494342',guide='88402a',journal='343745')
    path = OUT/'norberg.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.55,-.62],[0,11,0],117,None),
             ('interior',[.65,.36,-1],[1,5,-23],17,None),
             ('section',[1,0,0],[0,15,0],78,(0,.05)),
             ('joinery',[1,-.45,-.82],[-3,5,-23.35],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>-30)&(z<-18)&(abs(x)<15)&(y<10)&~np.isin(roles,["brace","mast"])
        if i==2:
            return (abs(x)<3.95)|(roles=="ishi")
        if i==3:
            keep = (abs(x+3)<.81)&(z<-16)&np.isin(roles,['arbor','lifter','drive','backer'])
            for role,offset in [('drive',[0,.48,-.74]),('backer',[0,-.54,.52]),('lifter',[0,1.35,.885])]:
                tri[keep&(roles==role)] += offset
            return keep
        return np.ones(len(tri),bool)
    compare('norberg',tri,rgb,views,filters)


if __name__=='__main__':
    main()
