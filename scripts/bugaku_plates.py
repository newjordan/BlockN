"""python -m scripts.bugaku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bugaku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='387586',pillar='ca311b',pile='a93621',gold='ffcd40',paper='ffad48',
                  skin='fff0cd',taiko='920e10',stage='efae55',screen='ffe6b5',seat='b57343',
                  sling='aa4926',cap='daa15b',rail='ff3819',hijiki='da4524',masu='f9cb75')
    path = OUT/'bugaku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.68,-1],[0,9,3],81,None),
             ('interior',[.38,.35,-1],[0,4,2],20,(2,-7)),
             ('section',[0,.06,-1],[0,16,0],43,(2,-1)),
             ('joinery',[.74,.66,-1],[0,.46,0],5.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<7.7)&(z<13)&(abs(x)<14)&(roles!='sea')
        if i==2:
            mask = (abs(x)<15)&(tri[:,:,2].min(1)<1)&(tri[:,:,2].max(1)>-1)&(roles!='sea')
            tri[mask,:,2] = tri[mask,:,2].clip(-1,1)
            return mask
        if i==3:
            keep = (abs(x)<1.51)&(abs(z)<1)&np.isin(roles,['sling','cap','kusabi'])
            tri[keep&(roles=='cap')] += [0,1.1,0]
            tri[keep&(roles=='kusabi')] += [0,0,-1.1]
            return keep
        return np.ones(len(tri),bool)
    compare('bugaku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
