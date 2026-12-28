"""python -m scripts.lhuentse_plates [--reload]"""
import sys
import numpy as np
from core.architecture.lhuentse import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold="ffc34d",red="cb291c",azure="205683",jade="208779",paper="ffebc2",
                  fork="a35329",step="df964e",beak="8e3020",shake="884339",post="642923",wheel="be5621",arm="df733a")
    path = OUT/'lhuentse.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.37,.33,-1],[0,31,-5],201,None),
             ('interior',[.52,.62,-1],[0,28,-2],29,None),
             ('section',[1,0,0],[0,45,-2],58,None),
             ('joinery',[1,.53,-.55],[0,25.5,-6.4],7.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<10)&(tri[:,:,1].max(1)<29.99)&(tri[:,:,1].min(1)>=24)
        if i==2:
            return (x<.41)&(x>-10)&(y>19)
        if i==3:
            keep = (abs(x)<1)&(y>23)&(y<26)&np.isin(roles,['fork','step','beak','kusabi'])
            tri[roles=='step',:,1] += .8
            tri[roles=='beak',:,1] += 1.6
            tri[roles=='kusabi',:,0] += 1.5
            return keep
        return np.ones(len(tri),bool)
    compare('lhuentse',tri,rgb,views,filters)


if __name__=='__main__':
    main()
