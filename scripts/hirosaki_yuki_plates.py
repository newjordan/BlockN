"""python -m scripts.hirosaki_yuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hirosaki_yuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='e6effa',ice='7fadc0',paper='ffbf54',lacquer='b12217',rail='cb331d',
                  heart='ffb364',east='ac532d',west='ac532d',oak='128580',drop='a43b23')
    path = OUT/'hirosaki_yuki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.61,.65,-1],[0,10,0],116,None),
             ('interior',[.39,.24,-1],[0,14,0],21,(2,-2)),
             ('section',[0,0,-1],[0,24,0],54,(2,-.3)),
             ('joinery',[.36,.63,-1],[26,10.69,-2.4],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            return (abs(z)<11)&(abs(x)<27)&((y<21) if i==1 else True)
        if i==3:
            keep = (z<0)&(x>20)&np.isin(roles,['heart','east','oak'])
            tri[keep&(roles=='heart')] += [-.36,-.45,0]
            tri[keep&(roles=='east')] += [.36,.45,0]
            tri[keep&(roles=='oak')] += [0,1.55,0]
            return keep
        return np.ones(len(tri),bool)
    compare('hirosaki_yuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
