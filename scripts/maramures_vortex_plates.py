"""python -m scripts.maramures_vortex_plates [--reload]"""
import sys
import numpy as np
from core.architecture.maramures_vortex import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(saddle="be5827",shoulder="da8c42",tusk="ffcc39",gold="ffd45e",bronze="d58438",
                  hill="586344",verdigris="4cb8a0",log="904723",pine="af602d",shale="283752",ash="43516a",light="ffcb61")
    name = 'maramures_vortex'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.32,-1],[0,28,0],83,None),
             ('interior',[.42,.29,-1],[0,25,0],17,(2,-2)),
             ('section',[0,0,-1],[0,31,0],79,(2,0)),
             ('joinery',[.72,.75,-1],[6.85,27.95,0],6.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(y<31)&(tri[:,:,2].max(1)>-2)
        if i==2:
            return tri[:,:,2].max(1)>0
        if i==3:
            keep = (tri[:,:,0].min(1)>5.64)&(abs(tri[:,:,2]).max(1)<2.91)&np.isin(roles,['saddle','shoulder','tusk'])
            tri[roles=='shoulder',:,1] -= 1.65
            tri[roles=='tusk',:,0] += 1.6
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
