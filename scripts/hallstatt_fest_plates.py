"""python -m scripts.hallstatt_fest_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hallstatt_fest import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hammer='bc461d',foot='138985',pin='ffbc20',patina='266566',
                  sea='388a83',slate='263e51',mast='762416',red='a63016',gold='ffc442',
                  lamp='ffac29',sky='207999',amber='ffce69',ruby='a82635',floor='be8757',
                  runner='ad1b28',salt='fffaef',knee='c56025',ray='e49841',seat='8e4124')
    path = OUT/'hallstatt_fest.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.88,.55,-1],[0,29,0],125,None),
             ('interior',[.56,.38,-1],[0,17,-32],51,None),
             ('section',[0,0,-1],[0,20,-16],46,None),
             ('joinery',[.55,.42,-1],[11.8,18,-32],8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (z>-39)&(z<-20)&(x<15.4)&~np.isin(roles,['sea','slate','patina'])
        if i==2:
            return ((z>-17)&(z<-14)) | ((abs(z+16)<8.01)&np.isin(roles,["runner","floor","red","gold","rail"])&(y<2))
        if i==3:
            keep = (x>8)&(abs(z+32)<1)&np.isin(roles,['hammer','foot','pin'])
            tri[keep&(roles=='foot'),:,1] += 1.66
            for sign in (-1,1):
                tri[keep&(roles=='pin')&((x-10)*sign>0)] += [0,-.32*sign*1.65,-1.65]
            return keep
        return np.ones(len(x),bool)
    compare('hallstatt_fest',tri,rgb,views,filters)


if __name__=='__main__':
    main()
