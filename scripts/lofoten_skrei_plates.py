"""python -m scripts.lofoten_skrei_plates [--reload]"""
import sys
import numpy as np
from core.architecture.lofoten_skrei import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pier="8c4123",fork="f6a644",draw="15d8ca",lock="f65126",over="ffc567",under="c76429",rib="c77533",lining="eda948",red="b33e26",trim="edbe79",prow="74341d",gold="ffcf41",snow="b8d5df",tar="264152",iron="355469",slate="43657b",ice="92dcff",amber="ffd76b",ember="ff6312",deck="ad673e")
    name = "lofoten_skrei"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.75,.45,-1],[0,10,0],94,None),
             ('interior',[.32,.24,-1],[0,10,21],37,None),
             ('section',[0,0,-1],[0,10,0],31,(2,-3)),
             ('joinery',[.8,.55,-1],[12,4.8,2.4],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            tri[r=='deck',:,2] = np.maximum(9,tri[r=='deck',:,2])
            return ((z>9)|(r=='deck'))&~np.isin(r,['tar','iron','slate','lining','ridge','snow','prow','trim','gold'])
        if i==2:
            return ((abs(z)<3)|np.isin(r,['lining','deck','ridge']))&(r!='snow')
        if i==3:
            tri[r=='fork'] += [0,1.3,0]
            tri[r=='draw'] += [1.4,-.45,0]
            tri[r=='lock'] += [-1.4,.45,0]
            return (x>10)&(abs(z-2.4)<.6)&np.isin(r,['pier','fork','draw','lock'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
