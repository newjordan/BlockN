"""python -m scripts.bazam_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bazam import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(vermilion='b63720',gold='ffc33e',jade='157568',river='458698',
                  shake='93402a',kawara='287578',beak='ca713a',lock='ffcd43',drop='80312a')
    path = OUT/'bazam.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.8,1],[0,5,0],201,None),
             ('interior',[.33,.39,1],[0,3,43],19,None),
             ('section',[1,0,0],[0,2,42],58,None),
             ('joinery',[1,.35,.45],[4,-2.4,21],3.6,None)]
    x,y,z = tri.mean(1).T.copy()
    low,high = tri.min(1),tri.max(1)
    def filters(i):
        if i==1:
            keep = ((low[:,0]>=-5.1)&(high[:,0]<=5.1)&(low[:,2]>=21)&(high[:,2]<=63)&
                    (high[:,2]>32)&(low[:,2]<50)&(y>0)&~np.isin(roles,['kawara','ridge','rafter']))
            tri[keep,:,2] = tri[keep,:,2].clip(32,50)
            return keep
        if i==2:
            return ((x<0)&(low[:,0]>=-6.01)&(high[:,0]<=6.01)&(low[:,2]>=14.99)&
                    (high[:,2]<=69.01)&(y<9.2)&((y<.33)|(high[:,2]<=63.01)))
        if i==3:
            keep = ((x>3.6)&(x<4.4)&(low[:,1]>-3.21)&(high[:,1]<-1.59)&
                    (high[:,2]>19)&(low[:,2]<23)&np.isin(roles,['beak','lock']))
            keep &= (roles!='lock')|(abs(y+2.4)<.27)
            tri[keep,:,2] = tri[keep,:,2].clip(19.8,22.2)
            tri[keep&(roles=='lock'),:,0] += .93
            return keep
        return np.ones(len(tri),bool)
    compare('bazam',tri,rgb,views,filters)


if __name__=='__main__':
    main()
