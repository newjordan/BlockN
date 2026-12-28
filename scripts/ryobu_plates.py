"""python -m scripts.ryobu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ryobu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(oya='e84520',hikae='bf3216',nuki='ed6928',sashi='bd3722',
                  shimaki='d73114',kasagi='452e32',cap='262231',tablet='214049',
                  gold='ffd361',tide='58949f',silk='ffdb73',rim='392331',deck='c58855',
                  post='ce341f',rail='e55121',taruki='e69139',beam='be371e')
    path = OUT/'ryobu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.48,1],[0,5,0],103,None),
             ('interior',[-.6,.29,-1],[19,2.5,2],9,(2,-1)),
             ('section',[0,0,-1],[0,9,40],48,(2,40)),
             ('joinery',[.75,.45,-1],[-7,11,0],9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>14)&(z<9)&~np.isin(roles,['kawara','ridge','tide'])
        if i==3:
            keep = (abs(z)<6)&((x<0)|(roles=='nuki'))&np.isin(roles,['oya','nuki','kusabi','sashi'])
            tri[keep&(roles=='nuki'),:,1] += 1.35
            tri[keep&(roles=='sashi'),:,1] -= 1.25
            tri[keep&(roles=='oya')] += [-1,0,4]
            upper = (tri[:,:,1].max(1)>10.32) | ((y>10) & (np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]<0) & (tri[:,:,1].min(1)>9.91))
            tri[keep&(roles=='kusabi'),:,1] += 2.1
            tri[keep&(roles=='kusabi')&upper,:,1] += .42
            return keep
        return np.ones(len(tri),bool)
    compare('ryobu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
