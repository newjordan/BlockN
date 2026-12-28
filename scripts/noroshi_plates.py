"""python -m scripts.noroshi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import noroshi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ironrib='682e1f',band='dd862b',pan='34303a',trunnion='475666',
                  horn='a53415',clamp='ffc219',pillow='459889',keeper='d98435',
                  stem='ab4215',strut='cc6033',deck='ecad60',kurin='ffc24b')
    path = OUT/'noroshi.glb'
    if '--reload' not in sys.argv:
        export(path,noroshi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.38,1],[0,29,-11],122,None),
             ('interior',[.54,.42,1],[0,37,0],22,None),
             ('section',[1,.01,0],[0,24,0],56,None),
             ('joinery',[-1,.52,.47],[2.4,45.8,0],4.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<7)&(abs(z)<6)&((z<2.7)|(y>42.5))
        if i==2:
            return (x>=-4)&(x<2.8)&(z>-10)&(roles!='ishi')
        if i==3:
            keep = (x>1.9)&(x<3)&(y>44.3)&(roles!='stem')&(abs(z)<2)
            tri[roles=='clamp',:,1] += .96+.24*(y[roles=='clamp'][:,None]>46.26)
            tri[roles=='keeper',:,1] += .58
            tri[roles=='horn',:,2] += np.sign(z[roles=='horn'])[:,None]*.43
            tri[roles=='trunnion',:,0] -= .87
            return keep
        return np.ones(len(tri),bool)
    compare('noroshi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
