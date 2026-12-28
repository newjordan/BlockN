"""python -m scripts.iwakura_inban_plates [--reload]"""
import sys
import numpy as np
from core.architecture.iwakura_inban import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hashira='a53120',paper='fff7db',indigo='255887',nut='ffbe36',
                  screw='b95d29',platen='238579',grip='ae2619',rail='db3923')
    path = OUT/'iwakura_inban.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.87,.53,-1],[0,16,36],119,None),
             ('interior',[.65,.36,-1],[0,11,36],30,None),
             ('section',[1,0,0],[0,25,72],36,(0,4)),
             ('joinery',[.5,.46,-1],[3,1.75,-5],4.4,None)]

    original = tri[:,:,0].copy()
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            tri[:,:,0] = np.clip(tri[:,:,0],-10,10)
            return (abs(x)<10)&(abs(z-36)<9.1)&(y>=6.75)&(tri[:,:,1].min(1)>6.7)&(y<16.7)&~np.isin(roles,['ishi','rail'])
        if i==2:
            tri[:,:,0] = original
            return (z>58)&(y>13)
        if i==3:
            keep = (abs(x-3)<1.6)&(abs(z+5)<1)&(y>0)&(y<4)
            tri[keep&np.isin(roles,['nut','grip'])&(x<3),:,0] -= .86
            return keep
        return np.ones(len(tri),bool)
    compare('iwakura_inban',tri,rgb,views,filters)


if __name__=='__main__':
    main()
