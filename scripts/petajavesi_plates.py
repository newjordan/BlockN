"""python -m scripts.petajavesi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.petajavesi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(log="ac5c34",heart="c27b48",pine="e9b673",gilt="ffcb4d",slate="374659",glass="93d9db",trim="fff1ce",tusk="ffbb33",counter="be381c",fork="ae6440",hood="e99d64",hip="693023",mast="8a4327",gablelog="bf7140",brace="db8e40")
    path = OUT/'petajavesi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.61,.47,-1],[0,22,0],83,None),
             ('interior',[.16,.14,-1],[0,13,3],33,None),
             ('section',[1,0,0],[0,28,0],67,None),
             ('joinery',[1,.54,-.24],[9,14,9],6.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (roles!='tympanum')&(z>-8)&(abs(x)<10.1)&(y<24)&~np.isin(roles,['slate','kawara','rafter'])
        if i==2:
            return x<.1
        if i==3:
            keep = (x>0)&(z>0)&np.isin(roles,['hip','bed','mast','fork','hood','tusk','counter'])
            for r,d in [('hood',1.25),('counter',.75),('tusk',.36),('bed',-.3),('mast',-.3)]:
                tri[keep&(roles==r),:,1] += d
            return keep
        return np.ones(len(tri),bool)
    compare('petajavesi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
