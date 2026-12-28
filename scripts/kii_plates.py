"""python -m scripts.kii_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kii import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='438598',rock='574c46',fork='8f381c',arm='f79732',drift='12a392',
                  rail='cb351a',railpost='982417',gold='ffb433',screen='cc9059',pack='994823')
    path = OUT/'kii.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.33,-1],[0,18,2],57,None),
             ('interior',[.6,.45,-1],[0,22,-2],13,None),
             ('section',[1,0,0],[0,21,0],48,None),
             ('joinery',[.84,.68,-1],[0,10.6,-3.9],6.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<7)&(y>16)&(y<26)&(z<1)
        if i==2:
            return (abs(x)<2.2)&(roles!='sea')
        if i==3:
            keep = (z< -1)&(abs(x)<.6)&(tri[:,:,1].min(1)>6.579)&(tri[:,:,1].max(1)<11.581)&~((y<6.581)&(roles=="arm"))&~((y>11.579)&(roles=="fork")&(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]<0))&np.isin(roles,['fork','arm','drift','brace'])
            tri[keep&(roles=='drift')] += [1.67,0,0]
            tri[keep&(roles=='arm')] += [0,1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kii',tri,rgb,views,filters)


if __name__=='__main__':
    main()
