"""python -m scripts.bhaktapur_tundal_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bhaktapur_tundal import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clay='af4530',rust='983423',ember='c05132',square='b48f77',plinth='924639',
                  brass='ecd078',gold='ffc961',brick='c26042',lattice='492525',nose='852822',
                  petal='ffb332',tundal='b65931',seat='69351f',tusk='309c97',rafter='de8950',
                  spine='df834c',lamp='f6b951',post='532318',floor='a16a43')
    name = 'bhaktapur_tundal'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.46,.31,1],[0,23,0],86,None),
             ('interior',[.54,.26,1],[0,16,5],18,None),
             ('section',[1,0,0],[0,25,0],72,None),
             ('joinery',[.54,.25,1],[0,13.55,10.9],4.7,None)]

    def filters(i):
        if i==3:
            mask = np.isin(r,['seat','tundal','tusk','petal'])&(abs(x)<1.15)&(z>9)&(y<18)
            tri[np.isin(r,['tundal','petal']),:,1] += 1.13
            tri[r=='tusk',:,2] += 1.13
            return mask
        if i==2:
            return ((tri[:,:,0].min(1)<.4)&(tri[:,:,0].max(1)>-4))|np.isin(r,['plinth','square'])
        if i==1:
            return ((z<14)&(x<6)&(y<18.8)&((z<8)|(x<-1))&~np.isin(r,['clay','rust','ember','deck','brick','lattice','rail','gold','brass','chain','tread','lamp','ishi']))|(r=='spine')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
