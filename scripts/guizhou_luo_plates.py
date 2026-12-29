"""python -m scripts.guizhou_luo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.guizhou_luo import members, ties
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tie='eeaa54',drift='ffcf32',screen='da8541',hide='ffe398',stave='ba3426',
                  red='ce3923',gold='ffbf49',post='b05b32',arm='9d361c',mast='823e21')
    name = 'guizhou_luo'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.32,.29,-1],[0,24,0],57,None),
             ('interior',[.42,.33,-1],[0,43,0],13,(2,-1.8)),
             ('section',[0,0,-1],[0,24,0],57,(2,0)),
             ('joinery',[.4,.72,-1],[2.32,6.55,-4.7],5.2,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['tie','drift'])&(y<7)&(z<-1)&(x>-2.3)
            tri[r=='drift',:,1] += 1.28
            # Move the entire adjacent member, never individual faces.
            groups = np.flatnonzero(r=='tie').reshape(-1,len(dict(ties())['tie'].faces))
            for group in groups:
                if x[group].mean()>2 and z[group].mean()<-2:
                    tri[group,:,0] += 1.18
                    tri[group,:,2] += .42
            return keep
        if i==1:
            return ~np.isin(r,['kawara','rib','arm','brace','gold','screen'])&(z<4)&(x*x+z*z<36)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
