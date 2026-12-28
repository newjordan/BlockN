"""python -m scripts.shiogura_plates [--reload]"""
import sys
import numpy as np
from core.architecture import shiogura
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='327589',salt='fff9dd',tray='c97d44',lid='d88a39',key='44e4ca',
                  saddle='ae452a',axle='ffd568',rope='eed995',bale='e8bc60',pier='aa492c')
    path = OUT/'shiogura.glb'
    if '--reload' not in sys.argv:
        export(path,shiogura.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.52,-1],[0,8,-3],78,None),
             ('interior',[.52,.41,-1],[14,6,-11],22,None),
             ('section',[0,0,-1],[14,10,0],25,(2,0)),
             ('joinery',[.61,.42,-1],[14,16.48,-26],4.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>-16.2)&(x<22.3)&(y<11.99)&(roles!='renji')
        if i==2:
            return (abs(z)<4)|np.isin(roles,['kawara','keta','ridge','ishi'])
        if i==3:
            keep = (x>10)&((z<-24)|(roles=='axle'))&np.isin(roles,['lid','key','saddle','axle'])
            tri[keep&(roles=='lid'),:,1] += 1.28
            tri[keep&(roles=='axle'),:,1] += .55
            tri[keep&(roles=='key'),:,2] -= 1.14
            return keep
        return np.ones(len(tri),bool)
    compare('shiogura',tri,rgb,views,filters)


if __name__=='__main__':
    main()
