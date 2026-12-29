"""python -m scripts.paijanne_sointu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paijanne_sointu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='21547a',nose='da8736',heel='cb551e',shoe='633323',ash='ffe043',
                  birch='80cbbf',copper='318784',seam='17454e',lining='eaa45a',gold='ffca58',
                  red='b63b20',seat='ffbd71',pipe='ce793a',mouth='301820',mast='904520')
    name = 'paijanne_sointu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.38,.84,-1],[0,15,18],119,None),
             ('interior',[-.7,.17,-1],[26,14,18],51,(2,3)),
             ('section',[-1,0,0],[0,18,18],72,(0,0)),
             ('joinery',[.58,.56,-1],[48,26.5,0],10,(0,45))]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['heel','shoe','ash','birch'])&(abs(z)<1.2)&(x>25)
            tri[r=='heel',:,1] += 1.9
            tri[r=='ash',:,2] -= 2.4
            tri[r=='birch',:,2] += 2.4
            return keep
        if i==1:
            return (x>6)&(z<40)
        if i==2:
            return (x<5)&(r!='lake')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
