"""python -m scripts.awa_shio_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_shio import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lap='e7a449',chord='15968d',rail='b93217',pale='cf5923',walk='e1ad6b',
                  runner='904120',bearer='ad4822',lamp='ffdc76',paper='ffe6a4',gold='ffb335',
                  post='932d14',bracket='d9621b',masu='f6b94b',lattice='773812')
    path = OUT/'awa_shio.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.66,.56,-1],[0,17,0],100,None),
             ('interior',[.47,.68,-1],[6,17,0],23,(2,-4)),
             ('section',[0,0,-1],[0,20,0],54,(2,0)),
             ('joinery',[1,.82,.28],[8.6,18.4,2.3],12,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (y<22)&~np.isin(roles,['paper','lattice','cap','kawara'])
        if i==2:
            return (abs(x)<18)&(z<4)&~np.isin(roles,['paper','lattice'])
        if i==3:
            keep = (x>5)&(abs(y-17.6)<.5)&(((roles=='lap')&(abs(z)<4))|((roles=='chord')&(z>0)&(z<8)))
            tri[keep&(roles=='chord')] += [0,1.65,0]
            return keep
        return np.ones(len(tri),bool)
    compare('awa_shio',tri,rgb,views,filters)


if __name__=='__main__':
    main()
