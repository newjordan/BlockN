"""python -m scripts.zulawy_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zulawy import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(stock='78422c',brace='b44221',tongue='0e9788',key='ffbe23',
                  kawara='b2492c',ridge='682c20',cap='734021',apron='268076',finial='ffbd37')
    path = OUT/'zulawy.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.42,-1],[0,12,-10],156,None),
             ('interior',[.39,.36,-1],[0,3,-39],21,None),
             ('section',[0,0,-1],[0,16,-40],39,None),
             ('joinery',[.53,.35,-1],[1.2,4.3,-45],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<11)&(z<-24)&(y<5.53)&~np.isin(roles,['ishi','board'])
        if i==2:
            return (abs(x)<12)&(tri[:,:,2].max(1)>-40.1)&(tri[:,:,2].min(1)<-39.5)
        if i==3:
            keep = (z<-44.5)&(x>=0)&(x<=2.5)&np.isin(roles,['stock','lintel','brace','tongue','key'])
            tri[keep&(roles=='lintel')] += [0,.64,0]
            tri[keep&(roles=='stock')] -= [.5,0,0]
            tri[keep&(roles=='key')] -= [0,0,1.2]
            return keep
        return np.ones(len(tri),bool)
    compare('zulawy',tri,rgb,views,filters)


if __name__=='__main__':
    main()
