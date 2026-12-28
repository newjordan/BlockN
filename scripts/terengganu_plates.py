"""python -m scripts.terengganu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.terengganu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade="218569",gold="ffbf32",clay="ab4226",ochre="cf6134",screen="8b3622",
                  spine="b9602c",west="edac61",east="16bda4",post="9a331e",pendant="ffdb84")
    path = OUT/'terengganu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.45,-1],[0,9,0],100,None),
             ('interior',[.28,.38,-1],[0,8,-7],16,None),
             ('section',[0,0,-1],[0,12,0],41,None),
             ('joinery',[.42,.95,-1],[0,4,-18],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>-14)&(abs(x)<6)&(y<12.1)&~np.isin(roles,['clay','ochre','rafter'])
        if i==2:
            keep = tri[:,:,2].max(1)>1.9
            tri[keep,:,2] = np.maximum(tri[keep,:,2],1.9)
            return keep
        if i==3:
            keep = (abs(x)<6)&(tri[:,:,2].max(1)<=-16)&np.isin(roles,['spine','west','east'])
            tri[keep,:,0] = np.clip(tri[keep,:,0],-2,2)
            tri[keep&(roles!='spine')] += [0,1.1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('terengganu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
