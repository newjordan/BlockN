"""python -m scripts.haguro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.haguro import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='d8863f',seat='388291',tusk='b53a1c',lock='ffbf35',foot='975129',
                  gold='ffbe44',light='ffda79',door='c88955',masu='e9a45b',hijiki='ad4728')
    path = OUT/'haguro.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.72,.24,-1],[0,10,-11],69,None),
             ('interior',[.54,.52,-1],[0,3,2],25,(2,-3)),
             ('section',[0,0,-1],[0,18,0],42,(2,0)),
             ('joinery',[-1,.45,1],[0,5.2,6.25],2.15,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<5.41)&~np.isin(roles,['kawara','fascia','ridge','gold'])
        if i==3:
            keep = (abs(x)<.21)&(abs(z-6.25)<.26)&(y<6)&np.isin(roles,['heel','seat','tusk','lock','foot'])
            for role,offset in [('heel',[0,.72,0]),('tusk',[0,.65,0]),('lock',[-.48,0,0]),('foot',[0,-.15,0])]:
                tri[keep&(roles==role)] += offset
            return keep
        return np.ones(len(tri),bool)
    compare('haguro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
