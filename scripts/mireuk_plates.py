"""python -m scripts.mireuk_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mireuk import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(column='b33626',mast='a93321',spine='246861',wing='39947c',
                  crown='dd5034',pad='fbb559',binder='226866',lattice='943426',
                  tail='ce492c',cheekbeam='23958c',gold='ffbf36',petal='e96528',
                  rail='f39f35',baluster='ae291c',band='fdbc55',coretie='276a68')
    path = OUT/'mireuk.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.34,-1],[0,21,0],68,None),
             ('interior',[.23,-.25,-1],[0,13,0],28,(2,-4.8)),
             ('section',[-1,0,0],[0,24,0],58,(0,0)),
             ('joinery',[-.65,.69,-1],[-16,6.94,-16],6.6,None)]

    def filters(i):
        if i==3:
            x,y,z = tri.mean(1).T
            keep = np.isin(roles,['tail','cheekbeam']) & (x<-13) & (z<-13) & (y<8)
            cheeks = roles=='cheekbeam'
            tri[cheeks,:,1] += 1.15
            tri[cheeks,:,0] += np.sign(x[cheeks,None]+16)*.27
            return keep
        return np.ones(len(tri),bool)
    compare('mireuk',tri,rgb,views,filters)


if __name__=='__main__':
    main()
