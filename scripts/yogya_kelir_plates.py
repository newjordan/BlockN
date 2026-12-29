"""python -m scripts.yogya_kelir_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yogya_kelir import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(anjang='168a81',cross='dc5225',front='ffc942',side='ffd14b',neck='bc703e',
                  gold='ffc742',red='aa2b1c',jade='137d79',flower='ffda68',saka='99381c',
                  kelir='fff1c6',shadow='291921',mat='a77b42',weft='dec387',pad='beb9af',
                  ochre='eead4f',clay='b34b2a',ember='96371f',rail='bb4125')
    path = OUT/'yogya_kelir.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.61,.44,-1],[0,12,0],94,None),
             ('interior',[-.16,.27,-1],[0,4,0],29,(2,-4)),
             ('section',[0,0,-1],[0,15,0],72,(2,-6.2)),
             ('joinery',[.66,.66,-1],[8,14.8,-6],5.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return np.isin(roles,['board','shadow','kelir','stick','red','jade','gold'])&(y<10)
        if i==3:
            keep = (x>5)&(z<-3)&np.isin(roles,['neck','front','side','anjang','cross'])
            for role,delta in [('neck',[0,-.85,0]),('cross',[0,.95,0]),
                               ('front',[0,0,-1.25]),('side',[1.25,.95,0])]:
                tri[keep&(roles==role)] += delta
            return keep
        return np.ones(len(tri),bool)
    compare('yogya_kelir',tri,rgb,views,filters)


if __name__=='__main__':
    main()
