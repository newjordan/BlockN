"""python -m scripts.yukimine_plates [--reload]"""
import sys
import numpy as np
from core.architecture import yukimine
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='adbaca',snow='edf7ff',paper='ffbc52',lamp='ffcf64',gilt='ffc122',
                  pier='ae3923',blade='b85629',collar='cd8143',hemp='ffc875',panel='68331e',
                  crest='51362b',reed='c58643',rush='a76535',tatami='e0b76c',bed='883c27',
                  west='d36127',east='d36127',munagi='d79a53',peg='ffcf37')
    path = OUT/'yukimine.glb'
    if '--reload' not in sys.argv:
        export(path,yukimine.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.85,.64,-1],[0,11,0],104,None),
             ('interior',[.38,.42,-1],[0,13,-31],43,(2,-44)),
             ('section',[0,0,-1],[0,13,-35],31,(2,-35.15)),
             ('joinery',[.65,.5,-1],[0,24.35,-35],3.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,2].max(1)<-12)&~np.isin(roles,['snow','reed','rush','batten','crest','panel','paper','renji','earth'])
        if i==3:
            keep = (abs(tri[:,:,2]+35).max(1)<=1.5)&np.isin(roles,['west','east','munagi','peg','bed'])
            for role,offset in [('west',[-.65,0,0]),('east',[.65,0,0]),('peg',[0,.85,0]),('bed',[0,-.42,0])]:
                tri[roles==role] += offset
            return keep
        return np.ones(len(tri),bool)
    compare('yukimine',tri,rgb,views,filters)


if __name__=='__main__':
    main()
