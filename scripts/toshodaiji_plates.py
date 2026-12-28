"""python -m scripts.toshodaiji_plates [--reload]"""
import sys
import numpy as np
from core.architecture import toshodaiji
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(koryo='ad4827',frog='efac49',crown='34716b',abacus='47746c',
                  paper='fff3d4',gravel='aba28d',entasis='904127',gilt='ecae36',
                  dais='8c281d',masu='d2944b',keta='a33120',pad='91867a')
    path = OUT/'toshodaiji.glb'
    if '--reload' not in sys.argv:
        export(path,toshodaiji.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.53,-1],[0,5,14],111,None),
             ('interior',[.32,.46,-1],[0,7,0],40,None),
             ('section',[-1,0,0],[0,11,0],44,(0,0)),
             ('joinery',[.45,.38,-1],[0,11.9,-12],7,None)]

    def filters(i):
        if i==1:
            return (tri[:,:,1].max(1)<13.3) & (tri[:,:,2].min(1)>-8) & (tri[:,:,2].max(1)<16)
        if i==2:
            return tri[:,:,2].max(1)<20
        if i==3:
            keep = np.isin(roles,['frog','crown','koryo']) & (tri[:,:,2].max(1)<-11) & (abs(tri[:,:,0].mean(1))<3)
            tri[roles=='frog',:,1] += .62
            tri[roles=='frog',:,0] += .23*np.sign(tri[roles=='frog',:,0].mean(1))[:,None]
            tri[roles=='crown',:,1] += 1.08
            return keep
        return np.ones(len(tri),bool)
    compare('toshodaiji',tri,rgb,views,filters)


if __name__=='__main__':
    main()
