"""python -m scripts.surakarta_gong_plates [--reload]"""
import sys
import numpy as np
from core.architecture.surakarta_gong import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clay='b44225',ember='d75830',ochre='f09e36',court='589183',hip='ffc853',
                  saka='87241a',band='ffd139',long='b4371d',short='ffb132',post='bd4323',
                  fork='be5528',dog='ffcb26',yoke='168583',gong='fabc43',brass='f5cb62',
                  pendant='ffba27',crest='ffd141',ridge='882519',case='862518',cord='fff4cf')
    path = OUT/'surakarta_gong.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.62,-1],[0,8,0],143,None),
             ('interior',[.38,.31,-1],[0,7,0],39,None),
             ('section',[0,0,-1],[0,16,0],41,None),
             ('joinery',[.84,.51,-1],[2,3.53,-8],2.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<18.1)&(abs(z)<10)&(y<17.61)&~np.isin(roles,['clay','ochre','ember','hip','rafter','purlin'])
        if i==2:
            return (abs(x)<19)&(z>-.2)&(z<16.5)
        if i==3:
            keep = (abs(z+8)<.51)&(x>-2.61)&(x<3)&np.isin(roles,['dog','fork','yoke'])
            tri[keep&(roles=='dog')] += [0,.25,-.89]
            tri[keep&(roles=='yoke')] += [0,.88,0]
            return keep
        return np.ones(len(x),bool)
    compare('surakarta_gong',tri,rgb,views,filters)


if __name__=='__main__':
    main()
