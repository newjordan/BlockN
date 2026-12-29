"""python -m scripts.asante_adae_plates [--reload]"""
import sys
import numpy as np
from core.architecture.asante_adae import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffbd15',crotch="b95126",lintel="df984c",jade="18bbc5",gold="ffba30",black="301f24",red="bb301c",cream="ffefbe",ground="957555",earth="aa5331",straw="b97738",honey="ce9442",reed="92602e",rib="6b361f")
    name = "asante_adae"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.52,.62,-1],[0,13,0],114,None),
             ('interior',[.42,.44,-1],[0,7,2],40,(2,-14)),
             ('section',[-1,0,0],[0,19,0],44,(0,0)),
             ('joinery',[.62,.47,-1],[13,13.4,-13],5.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='jade'] -= [0,0,1.55]
            tri[r=='amber'] += [0,0,1.55]
            return (abs(x-13)<1.2)&(abs(z+13)<1.3)&(y>11.58)&(y<14.6)&np.isin(r,['crotch','lintel','jade','amber'])
        if i:
            central = (abs(x)<16)&(z>-18.2)&(z<16)&(r!='ground')
            if i==2:
                return central
            frame = np.isin(r,['board','earth','tread','post','span','lintel','joist','crotch','jade','amber'])
            furnishings = np.isin(r,['red','black','gold'])&(abs(x)<14)&(abs(z)<14)
            return central&(y<14)&(frame|furnishings)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
