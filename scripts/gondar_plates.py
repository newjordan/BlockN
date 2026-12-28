"""python -m scripts.gondar_plates [--reload]"""
import sys
import numpy as np
from core.architecture import gondar
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hub='c3522c',principal='dd9849',wedge='14bca5',gold='ffbe35',red='c43524',
                  blue='244d7c',linen='fff3ca',grille='c18440',kawara='ba8041',capital='dd672e',
                  ring='db983a',rafter='ad612e',valance='992c1a',post='aa522d')
    path = OUT/'gondar.glb'
    if '--reload' not in sys.argv:
        export(path,gondar.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.38,-1],[0,12,0],60,None),
             ('interior',[.32,.36,-1],[0,7,-7],19,(2,-12)),
             ('section',[0,0,-1],[0,15,0],56,(2,0)),
             ('joinery',[.58,.7,1],[0,24.8,-2.25],4.15,(2,-4))]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,['kawara','rafter','valance','grille','purlin'])
        if i==2:
            return (tri[:,:,2].min(1)<2)&(tri[:,:,2].max(1)>=0)
        if i==3:
            keep = (abs(x)<-z*gondar.SPLAY)&np.isin(roles,['hub','principal','wedge'])
            tri[keep&(roles=='hub'),:,1] += 1.06
            tri[keep&(roles=='principal'),:,2] -= .42
            tri[keep&(roles=='wedge'),:,0] += .97
            return keep
        return np.ones(len(tri),bool)
    compare('gondar',tri,rgb,views,filters)


if __name__=='__main__':
    main()
