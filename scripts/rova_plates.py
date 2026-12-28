"""python -m scripts.rova_plates [--reload]"""
import sys
import numpy as np
from core.architecture.rova import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jamb="9d4221",carrier="ed9e46",tusk="ffcd16",mast="b85824",
                  column="e3b777",wall="a45530",diamond="ffcf81",spindle="f3ce99",
                  slate="434454",shingle="575463",gablewood="ba6236",horn="d88738",
                  frieze="912516",rail="902f1a",inner="8c3516",brace="dd924b")
    path = OUT/"rova.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.92,.42,-1],[0,19,0],59,None),
             ('interior',[.48,.39,-1],[0,8,0],18,None),
             ('section',[1,0,0],[0,21,0],49,None),
             ('joinery',[1,.64,-.72],[0,6.52,10.22],3.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((tri[:,:,1].max(1)<13)&(tri[:,:,2].min(1)>-5.9)&~np.isin(roles,['wall','screen','slate','shingle'])&((roles!='board')|((tri[:,:,2].min(1)>2)&(x<3))))|np.isin(roles,['mast','ishi'])
        if i==2:
            return ((abs(x)<1.4)|np.isin(roles,['mast','ishi','newel','tread']))&~np.isin(roles,['wall','screen'])
        if i==3:
            keep = np.isin(roles,['carrier','tusk','jamb'])&(abs(x)<.5)&(z>9)&(tri[:,:,1].max(1)<6.81)
            tri[keep&(roles=='tusk'),:,1] += .82
            tri[keep&(roles=='carrier'),:,2] += 1.39
            return keep
        return np.ones(len(tri),bool)
    compare('rova',tri,rgb,views,filters)


if __name__=='__main__':
    main()
