"""python -m scripts.flores_niang_plates [--reload]"""
import sys
import numpy as np
from core.architecture.flores_niang import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast='883619',tie='de8c42',drift='fbcf49',reed='dbac6a',rim='ae562d',
                  prop='993d25',base='996234',foot='59423a',wall='793a21',stud='da8348',
                  rib='5e2d21',hoop='f69b37',straw='ae8056',rush='956643',palm='88603d',
                  fringe='5e4436',cap='241d20')
    name = 'flores_niang'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.29,.83,-1],[0,9,-35],117,None),
             ('interior',[.21,.18,-1],[0,9,3],24,(2,-1)),
             ('section',[0,0,-1],[0,16,0],36,(2,0)),
             ('joinery',[1,.68,-.8],[0,11.6,0],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<1.3)&(abs(z)<14)&np.isin(r,['mast','tie','drift'])
            tri[keep&(r=='drift'),:,0] += 2.5
            return keep
        if i:
            return (abs(x)<17)&(abs(z)<17)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
