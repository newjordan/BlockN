"""python -m scripts.roskilde_skib_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roskilde_skib import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(keel='b95c27',saddle='eba957',key='e73213',mast='924521',rib='cc7031',
                  sea='346974',tar='283b47',ochre='bb6240',prow='ea9927',screen='d59554',
                  king='b46526',aisle='923522',pew='e19841',cap='ce8736',web='dda044')
    path = OUT/'roskilde_skib.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.51,.61,-1],[0,13,0],145,None),
             ('interior',[.58,.35,-1],[0,17,3],47,None),
             ('section',[0,0,-1],[0,17,0],44,None),
             ('joinery',[.39,.65,-1],[0,34.4,0],6.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (tri[:,:,0].max(1)<=11.51)&(tri[:,:,0].min(1)>=-11.51)&((roles!='mast')|(abs(x)<11))&(z>-9)&(z<17)&~np.isin(roles,['sea','tar','ochre','cap'])
        if i==2:
            return (roles!='pew')&(tri[:,:,2].min(1)<.85)&(tri[:,:,2].max(1)>-.85)
        if i==3:
            keep = (abs(x)<2)&(abs(z)<2)&np.isin(roles,['saddle','key','keel'])
            rails = keep&(roles=='keel')
            tri[rails, :,0] += np.sign(x[rails,None])*.59
            tri[rails, :,1] += .94
            tri[keep&(roles=='key')] += [.85,-.35,-1.75]
            return keep
        return np.ones(len(x),bool)
    compare('roskilde_skib',tri,rgb,views,filters)


if __name__=='__main__':
    main()
