"""python -m scripts.gujo_odori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gujo_odori import members, path
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='ba3922',nose='ff8646',drift='13ab9c',river='397998',paper='fff0ba',
                  band='ce311e',bench='c74021',upright='9a2715',ridge='d79732')
    file = OUT/'gujo_odori.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    h,z0 = np.mean([path(i,1) for i in (0,1)],axis=0)
    views = [('exterior',[.33,.76,-1],[0,10,0],195,None),
             ('interior',[.52,.52,-1],[0,11,16],58,None),
             ('section',[1,0,0],[0,15,0],90,None),
             ('joinery',[.42,.57,-1],[-70.5,h+1.25,z0-2.3],3.65,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<17)&(z>-15)&(y<24)
        if i==2:
            return (tri[:,:,0].max(1)>2.7)&(tri[:,:,0].min(1)<3.3)
        if i==3:
            keep = (x<-69)&(z>6)&(z<9)&np.isin(roles,['heel','nose','drift'])
            tri[keep&(roles=='nose')] += [0,.48,0]
            tri[keep&(roles=='drift')] -= [0,0,.74]
            return keep
        return np.ones(len(tri),bool)
    compare('gujo_odori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
