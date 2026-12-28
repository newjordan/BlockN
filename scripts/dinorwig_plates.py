"""python -m scripts.dinorwig_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dinorwig import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sector="ac431a",bearer="cd873a",key="ffcc37",bed="552621",red="a42112",slate="526176",rail="394552",plate="db8730")
    path = OUT/'dinorwig.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.65,-1],[0,16,4],111,None),
             ('interior',[.58,.32,-1],[0,16,12],42,None),
             ('section',[1,0,0],[9,16,5],113,None),
             ('joinery',[1,.48,.52],[10.6,29,54],11,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<6.6)&(z>0)&(z<24)&(x<4.5)&~np.isin(roles,["gable","kawara","red"])
        if i==2:
            return (x>6.4)&(x<11.6)&~np.isin(roles,["kawara","red","rafter"])
        if i==3:
            keep = (x>9)&np.isin(roles,['sector','key','bearer','bed'])
            tri[keep&(roles=='key'),:,0] += 2.3
            tri[keep&(roles=='bearer'),:,1] += 1.5
            return keep
        return np.ones(len(tri),bool)
    compare('dinorwig',tri,rgb,views,filters)


if __name__=='__main__':
    main()
