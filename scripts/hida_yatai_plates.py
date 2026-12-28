"""python -m scripts.hida_yatai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_yatai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold="ffc34d",red="cb291c",azure="205683",jade="208779",paper="ffebc2",
                  bed="a35329",runner="df964e",post="642923",wheel="392124",arm="df733a")
    path = OUT/'hida_yatai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.45,-1],[0,17,0],111,None),
             ('interior',[.42,.24,-1],[0,9,-29],21,None),
             ('section',[0,0,-1],[0,21,0],49,None),
             ('joinery',[.7,.58,-1],[1.4,8.6,-30.5],6.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z<-12)&(y<21)
        if i==2:
            return (abs(x)<12)&(z>-23)&(z<-12)
        if i==3:
            keep = (x>0)&(x<3)&(z<-24)&np.isin(roles,['bed','runner','kusabi'])
            tri[roles=='runner',:,1] += .94
            tri[roles=='kusabi',:,0] += 1.22
            return keep
        return np.ones(len(tri),bool)
    compare('hida_yatai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
