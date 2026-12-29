"""python -m scripts.kartli_kera_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kartli_kera import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='89816a',oak='854128',amber='edb459',rust='c13e23',coal='342622',
                  seat='98482a',hearth='625353',slate='435266',lichen='677977',blue='58697f',
                  stair='c49365',bed='bf6632',cap='e6a853',slip='ce2517',drift='28485c')
    name = 'kartli_kera'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.37,.61,-1],[0,11,0],110,None),
             ('interior',[.31,-.66,-1],[0,20,3],37,(2,-9)),
             ('section',[0,0,-1],[0,18,0],40,(2,0)),
             ('joinery',[.8,1,-.55],[14,18,-14],4.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (tri[:,:,1].min(1)>16.99)&(tri[:,:,1].max(1)<17.81)&(x>-10)&(z<10)&np.isin(r,['cap','bed','slip','drift'])
            # Exclude coplanar undersides of the next course at the shared bearing.
            normal_y = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]
            keep &= ~((y>17.799)&(normal_y<0))
            tri[keep&(r=='cap'),:,1] += .85
            tri[keep&np.isin(r,['slip','drift']),:,1] += 1.94
            tri[keep&(r=='slip'),:,0] -= .24
            return keep
        if i in (1,2):
            return (abs(x)<16)&(z<16)&(r!="earth")&(abs(tri[:,:,0]).max(1)<16)&(abs(tri[:,:,2]).max(1)<16)
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
