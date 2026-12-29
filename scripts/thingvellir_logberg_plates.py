"""python -m scripts.thingvellir_logberg_plates [--reload]"""
import sys
import numpy as np
from core.architecture.thingvellir_logberg import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sod='607136',moss='768543',grass='94a748',lichen='abb756',plain='747362',peat='665033',
                  tar='364050',rust='a13920',oak='ac5928',tie='da933d',tusk='ffc538',
                  king='bc7229',spire='ffba38',bench='bb5427',bank='897463',rib='c97b37')
    name = 'thingvellir_logberg'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.38,.87,1],[0,4,0],96,None),
             ('interior',[.36,.12,-1],[0,6,27],23,(2,20.3)),
             ('section',[0,0,-1],[0,13,0],34,(2,0)),
             ('joinery',[.62,.86,1],[6,10.5,0],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z)<.5)&np.isin(r,['oak','tie','tusk'])
            tri[keep&(r=='tie'),:,0] -= 1.65
            tri[keep&(r=='tusk'),:,0] += .65
            tri[keep&(r=='tusk'),:,1] += .65
            return keep
        if i==2:
            return (abs(z)<10.1)&(abs(x)<8.1)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
