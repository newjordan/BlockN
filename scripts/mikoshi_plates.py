"""python -m scripts.mikoshi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import mikoshi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbd38',feather='ffe478',black='242230',lacquer='bf2213',
                  tassel='de341a',baluster='b72c17',cord='ffd567',rope='ecd493',
                  lock='ff4723',pole='df9742',bearer='882c1a',upright='a4311e',
                  koryo='cd833e',hashira='a9341c',skirt='402c25',drum='d79542')
    path = OUT/'mikoshi.glb'
    if '--reload' not in sys.argv:
        export(path,mikoshi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.6,.43,-1],[0,8,0],58,None),
             ('interior',[.49,.45,-1],[0,4,-15],14,None),
             ('section',[0,0,-1],[0,9,0],33,(2,-16)),
             ('joinery',[.65,.86,-1],[.9,2.48,-17.32],1.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<8.55)&(abs(x)<10)&((z<-12)|np.isin(roles,['board','ishi']))
        if i==2:
            return (z<-12)|np.isin(roles,['ridge','keta','kawara','taruki','fascia'])
        if i==3:
            keep = (z<-16)&(x<4)&(x>-.8)&np.isin(roles,['bearer','pole','lock'])
            tri[keep&(roles=='lock'),:,1] += .57
            tri[keep&(roles=='bearer'),:,2] += .35
            return keep
        return np.ones(len(tri),bool)
    compare('mikoshi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
