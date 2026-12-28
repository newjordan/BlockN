"""python -m scripts.suigun_plates [--reload]"""
import sys
import numpy as np
from core.architecture import suigun
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='267983',quay='80796e',deck='cd9964',rib='cf803e',lining='935533',
                  barrel='b85428',axle='e6aa62',tusk='ffce30',journal='5b3026',bush='427579',
                  chain='f6c264',boom='bf3322',hull='bc7338',wale='f5c867',jamb='973122',
                  lattice='c44827',baluster='d54224',summer='ac412d',lintel='c64929')
    path = OUT/'suigun.glb'
    if '--reload' not in sys.argv:
        export(path,suigun.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.38,-1],[0,22,0],136,None),
             ('interior',[.48,.45,-1],[0,6,-7],32,None),
             ('section',[0,0,-1],[0,20,0],47,(2,-.03)),
             ('joinery',[.68,.5,-1],[5,11.5,-18],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            boats = np.isin(roles,['hull','wale','stem','keel','floor','rib'])
            return ((boats&(abs(x)<4)) | ((abs(x)<9)&(y<15)&~np.isin(roles,['sea','summer','pier','spandrel','hull','wale','stem','keel','floor'])&~((x>0)&np.isin(roles,['lining','jamb','rib']))))
        if i==2:
            return (abs(x)<18)&(roles!='sea')
        if i==3:
            keep = (abs(x-5)<2)&np.isin(roles,['barrel','tusk','axle','journal','bush'])
            tri[roles=='tusk',:,2] -= 1.05
            tri[roles=='barrel',:,1] += 1.15
            tri[roles=='bush',:,1] -= .75
            return keep
        return np.ones(len(tri),bool)
    compare('suigun',tri,rgb,views,filters)


if __name__=='__main__':
    main()
