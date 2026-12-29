"""python -m scripts.roros_slede_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roros_slede import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork="b95122",blade="218789",pin="ffd43c",red="ae301b",gold="ffad37",lamp="ffcf76",snow="e4f0ff",seat="d34a22",mast="713422",rafter="de9144")
    path = OUT/'roros_slede.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'lamp':[.86,.14,.02]})
    tri,rgb,roles = reload(path)
    views = [("exterior",[.42,.48,1],[0,14,15],172,None),
             ("interior",[.36,.32,1],[0,8,0],31,None),
             ("section",[0,0,1],[0,19,0],46,None),
             ("joinery",[.35,.76,-1],[0,17.4,0],6.3,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(y<18)&~np.isin(roles,["strut","king","rafter","kawara","snow","gold","red","lamp"])&(z<6)&(z>-14)
        if i==2:
            return (abs(x)<13)&(z<.5)
        if i==3:
            keep = (abs(z)<.8)&np.isin(roles,["fork","blade","pin"])&(abs(x)<11)&(y>16)
            tri[keep&(roles=="blade"),:,1] += 1.24
            for s in (-1,1):
                tri[keep&(roles=="pin")&(s*x>0)] += [s*1.3/3,0,-1.3]
            rgb[keep] *= 1.25
            return keep
        return np.ones(len(x),bool)
    compare('roros_slede',tri,rgb,views,filters)


if __name__=='__main__':
    main()
