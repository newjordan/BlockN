"""python -m scripts.shiomi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import shiomi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='397789',reef='766958',guide='994121',eye='ee9536',fork='ba4216',
                  throat='f5bb65',drift='ffcd39',raft='d08a49',rail='dc3914',newel='d93711',
                  skin='944527',bulkhead='eda95f',strake='c85c32',hashira='b53719',slat='e2974d')
    path = OUT/'shiomi.glb'
    if '--reload' not in sys.argv:
        export(path,shiomi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.53,-1],[0,10,16],122,None),
             ('interior',[.4,.48,-1],[0,9,-4],37,None),
             ('section',[-1,.06,-.08],[-26,14,17],70,(0,-26)),
             ('joinery',[.62,.58,-1],[0,3,0],7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(tri[:,:,0]).max(1)<18)&(tri[:,:,2].min(1)>-16.1)&(z<7)&(tri[:,:,1].max(1)<11.7)&(tri[:,:,1].min(1)>2)&(roles!='kawara')
        if i==2:
            return ((x<-22)|(z>17))&(roles!='sea')
        if i==3:
            keep = (abs(x)<2)&(z<-15)&np.isin(roles,['guide','eye','fork','throat','drift'])
            tri[:,:,2] += 18
            tri[roles=='fork',:,0] *= 1.7
            tri[roles=='throat',:,2] += .8
            tri[roles=='drift',:,2] -= 1.6
            return keep
        return np.ones(len(tri),bool)
    compare('shiomi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
