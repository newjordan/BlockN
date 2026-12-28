"""python -m scripts.paro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paro import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(kawara='c45629',taruki='813225',fascia='ffc557',gold='ffc443',paint='268987',
                  pillar='a32617',capital='d67925',screen='603121',panel='f9eac9',frieze='9a261e',
                  heel='a44021',knuckle='158887',reach='df8a33',drift='ffdd36',ishi='676572')
    path = OUT/'paro.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.78,.49,1],[0,14,-24],82,None),
             ('interior',[.5,.43,1],[0,7,-5],19,None),
             ('section',[1,0,0],[0,7,-4],27,None),
             ('joinery',[1,.55,.65],[0,18.25,-20],6.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<-.4)&(z>-12)&(y<9.8)&(y>=5)&(roles!='reach')
        if i==2:
            return (tri[:,:,0].max(1)>=-4.4)&(tri[:,:,0].min(1)<=.31)&(z>-14)&(roles!="ishi")
        if i==3:
            keep = (abs(x)<.4)&(abs(z+20)<3.1)&(abs(y-18.25)<1)&np.isin(roles,['heel','knuckle','reach','drift'])
            tri[keep&(roles=='reach')] += [-1,.6,0]
            tri[keep&(roles=='heel')] += [1,-.6,0]
            tri[keep&(roles=='drift')] += [.9,1.35,0]
            return keep
        return np.ones(len(tri),bool)
    compare('paro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
