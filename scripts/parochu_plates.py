"""python -m scripts.parochu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.parochu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(vermilion='ba371e',jade='218569',gold='ffbf32',blue='3b6ab6',shake='4e656b',
                  river='479eab',tail='b9602c',mate='edac61',butterfly='16bda4',post='9a331e')
    path = OUT/'parochu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.29,1],[0,5,0],86,None),
             ('interior',[1,.37,.27],[0,3,0],19,None),
             ('section',[0,0,1],[0,6,0],83,None),
             ('joinery',[.42,1,.72],[-30,-5,6],14,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x<6)&(x>-17)&(y>=.8)&(y<5.32)&~np.isin(roles,['rafter','shake','girder'])
        if i==2:
            keep = tri[:,:,2].min(1)<0
            tri[keep,:,2] = np.minimum(tri[keep,:,2],0)
            return keep
        if i==3:
            keep = (tri[:,:,0].min(1)<0)&(z>5)&((y<-3)|(roles=='butterfly'))&np.isin(roles,['tail','mate','butterfly'])
            tri[keep,:,0] = np.clip(tri[keep,:,0],-35,-25)
            tri[keep&(roles=='tail')] -= [0,0,1.55]
            tri[keep&(roles=='mate')] += [0,0,1.55]
            tri[keep&(roles=='butterfly')] += [0,-1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('parochu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
