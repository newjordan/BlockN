"""python -m scripts.zafimaniry_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zafimaniry import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sun="ffc35a",mast="97331a",collar="f09233",dais="c16c30",seat="f7ad29",heart="76391a",spline="1ebead",leaf="e28839",inlay="ffba5a",plank="ab5429",thatch="d29648",horn="66331a",gable="94371b",cap="542812")
    path = OUT/'zafimaniry.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.49,-1],[0,14,2],106,None),
             ('interior',[.46,.72,-1],[0,16,25],28,None),
             ('section',[0,0,-1],[0,24,25],36,None),
             ('joinery',[.73,1,.53],[-9.44,23,19.55],3,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12)&((z>19.3)|(roles=="board"))&(y<23.72)&(y>10)&~np.isin(roles,["rafter","horn","thatch","gable","king"])
        if i==2:
            return (abs(z-25)<.85)|((roles=="cap")&(abs(z-25)<3))
        if i==3:
            keep = (x<-8)&(z>18)&(z<21)&np.isin(roles,['heart','leaf','spline'])
            tri[keep&(roles=='spline')] += [0,.59,0]
            tri[keep&(roles=='leaf')&(x>-9.6)] += [.34,0,0]
            tri[keep&(roles=='leaf')&(z>19.4)] += [0,0,.34]
            return keep
        return np.ones(len(tri),bool)
    compare('zafimaniry',tri,rgb,views,filters)


if __name__=='__main__':
    main()
