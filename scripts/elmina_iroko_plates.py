"""python -m scripts.elmina_iroko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.elmina_iroko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea="238994",sand="e8bc83",red="c72b18",ink="212639",cream="fff4d3",jade="008574",gold="ffd232",palm="df9c50",pier="84331c",heel="e47526",key="ffce24",packer="008574",rib="ab5724")
    name = 'elmina_iroko'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [("exterior",[.45,.65,-1],[0,7,-6],114,None),
             ("interior",[.24,.26,-1],[0,5,10],20,(2,0)),
             ("section",[0,0,-1],[0,11,6],30,(2,5)),
             ("joinery",[.73,.46,-1],[10,6,-30],4.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x-10)<1)&(abs(z+30)<1)&np.isin(r,["pier","heel","packer","key"])
            tri[keep&(r=="heel"),:,1] += 1.3
            tri[keep&(r=="key"),:,2] -= 1.65
            tri[keep&(r=="packer"),:,2] -= .85
            return keep
        if i==2:
            return (abs(x)<11)&(z<9)
        if i==1:
            return ((abs(x)<11)&(y<14)) | (r=="sand")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
