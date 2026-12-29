"""python -m scripts.iza_skit_plates [--reload]"""
import sys
import numpy as np
from core.architecture.iza_skit import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hill='617656',foot='9b9084',slate='374860',ash='50647a',cross='ffd35a',
                  copper='50a598',shaft='8a4730',arcade='e6994e',pale='f8bd74',pin='ffd130',
                  saddle='d68d46',cheek='a54a25',rafter='c87943',mast='91311b',tie='c07938')
    path = OUT/'iza_skit.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.62,.38,-1],[0,24,0],92,None),
             ('interior',[.32,.35,-1],[0,11,7],29,(2,.1)),
             ('section',[0,0,-1],[0,11,0],25,(2,.1)),
             ('joinery',[-.62,1.3,-1],[6,6.1,-16],2.95,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9)&(tri[:,:,2].max(1)>0)&(y<22)&~np.isin(roles,['ash','slate','copper','hill','gable'])
        if i==2:
            return (abs(x)<10)&(tri[:,:,2].max(1)>0)&((tri[:,:,2].min(1)<8)|(roles=='cheek'))&(roles!='hill')
        if i==3:
            keep = (abs(x-6)<5)&(abs(z+16)<12)&(tri[:,:,1].min(1)>5.799)&(tri[:,:,1].max(1)<6.201)&np.isin(roles,['cheek','saddle','pin'])
            tri[roles=='cheek',:,1] += .62
            tri[roles=='pin',:,1] += 1.17
            return keep
        return np.ones(len(x),bool)
    compare('iza_skit',tri,rgb,views,filters)


if __name__=='__main__':
    main()
