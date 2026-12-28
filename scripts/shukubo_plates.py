"""python -m scripts.shukubo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shukubo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(limb='263348',bow='535969',lamella='b94820',heart='d48037',
                  rail='ce3719',pillar='a63719',column='98301d',tatami='d9c78b',
                  coffer='dba348',landing='f4b462',cap='ffc638',terrace='928577')
    path = OUT/'shukubo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.42,.48,-1],[0,22,0],147,None),
             ('interior',[-1,.38,-.42],[44,38,0],44,(0,39)),
             ('section',[0,0,-1],[0,18,0],61,(2,0)),
             ('joinery',[-1,.55,-.6],[0,24.7,-2.6],3.35,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            tri[roles=='kusabi',:,2] -= .52
            return (abs(x)<1)&(y>22)&(z<0)&np.isin(roles,['bow','limb','kusabi','heart','lamella'])&~((roles=='lamella')&(x<0))
        if i==1:
            return (x>30)&(y<44.5)
        return np.ones(len(tri),bool)
    compare('shukubo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
