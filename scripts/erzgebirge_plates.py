"""python -m scripts.erzgebirge_plates [--reload]"""
import sys
import numpy as np
from core.architecture.erzgebirge import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ice='507692',frost='cbddea',shingle='296056',trim='bf3526',gold='ffbf37',
                  blade='ecc07a',hub='b34331',tongue='459591',pin='ffbc21',shaft='944535',
                  post='ca4c2c',coat='c42620',face='ffdda1',boot='242537',fir='197154',
                  capital='f6ac37',light='ffae22',candle='fff2d3',rail='cc3424',pale='dfac70')
    path = OUT/'erzgebirge.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.41,.42,1],[0,22,0],61,None),
             ('interior',[.56,.47,1],[5,11,9],17,None),
             ('section',[1,0,0],[0,23,0],54,None),
             ('joinery',[-1,.84,.54],[0,44.36,3.26],4.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (y>8.9)&(y<14)&np.isin(roles,["spoke","board","coat","face","fir","boot","light","gold"] )&(np.hypot(x,z)<13.9)
        if i==2:
            return x<.001
        if i==3:
            keep = (abs(x)<.41)&(z>1.59)&np.isin(roles,['hub','pin','tongue'])
            tri[keep,:,2] = tri[keep,:,2].clip(1.6,3.55)
            tri[keep&(roles=='pin'),:,1] += 1.48
            tri[keep&(roles=='tongue'),:,2] += 1.56
            return keep
        return np.ones(len(tri),bool)
    compare('erzgebirge',tri,rgb,views,filters)


if __name__=='__main__':
    main()
